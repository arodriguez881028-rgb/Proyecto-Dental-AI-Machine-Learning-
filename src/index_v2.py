
import json
import math
import sqlite3

from pathlib import Path
from collections import Counter

from preprocessing_utils import process_pdf
from chunking_utils import chunk_processed_pages
from rag_app import embed_texts


# ============================================================
# 1. CONFIGURACION
# ============================================================

DATA_DIR = Path("data")

PDF_DIR = DATA_DIR / "protocolos"

DB_PATH = DATA_DIR / "indice_v2.sqlite3"

TEMP_DB_PATH = DATA_DIR / "indice_v2_build.sqlite3"

TABLES_PATH = DATA_DIR / "tablas_validadas.json"

BATCH_SIZE = 8

EMBEDDING_DIMENSION = 1024

EXPECTED_CHUNKS = 872


# ============================================================
# 2. IDENTIFICAR PAGINAS CON POSIBLES TABLAS
# ============================================================

def load_table_pages() -> set:

    with open(
        TABLES_PATH,
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    pages = {
        (table["source"], table["page"])
        for table in data["tables"]
        if table["strategy"] == "lines"
    }

    return pages


# ============================================================
# 3. CREAR BASE DE DATOS V2
# ============================================================

def create_database(connection):

    connection.execute("""
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector TEXT NOT NULL,

            chunk_number INTEGER NOT NULL,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            length INTEGER NOT NULL,

            section TEXT,
            content_type TEXT,
            dentition TEXT,

            possible_table INTEGER NOT NULL,
            verification_status TEXT NOT NULL,

            metadata TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE INDEX idx_chunks_source
        ON chunks(source)
    """)

    connection.execute("""
        CREATE INDEX idx_chunks_page
        ON chunks(source, page)
    """)

    connection.commit()


# ============================================================
# 4. PROCESAR CORPUS
# ============================================================

def prepare_corpus() -> list[dict]:

    table_pages = load_table_pages()

    all_chunks = []

    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):

        pages = process_pdf(pdf_path)

        chunks = chunk_processed_pages(pages)

        for chunk in chunks:

            table_detected = (
                chunk["source"],
                chunk["page"],
            ) in table_pages

            # Documentos con estructura tabular conocida

            tabular_source = chunk["source"] in {
                "13406_chairside_guide_caries_lesions_permanent_teeth.pdf",
                "Tabla-dosis-antibióticos-pediatria.-v1.0..pdf",
                "Guia_Antibiotico_Pediatria_paginas_38_39.pdf",
            }

            chunk["possible_table"] = (
                chunk["possible_table"]
                or table_detected
                or tabular_source
            )

            chunk["verification_status"] = (
                "tabla_no_verificada"
                if chunk["possible_table"]
                else "texto_no_verificado"
            )

        all_chunks.extend(chunks)

        print(
            pdf_path.name,
            "|",
            len(chunks),
            "fragmentos",
            flush=True,
        )

    return all_chunks


# ============================================================
# 5. VALIDAR EMBEDDINGS
# ============================================================

def validate_embedding(vector):

    if len(vector) != EMBEDDING_DIMENSION:

        raise ValueError(
            f"Dimension incorrecta: {len(vector)}"
        )

    if not all(
        math.isfinite(value)
        for value in vector
    ):

        raise ValueError(
            "Embedding con valores no finitos"
        )

    if not any(vector):

        raise ValueError(
            "Embedding con todos sus valores a cero"
        )


# ============================================================
# 6. INSERTAR FRAGMENTOS
# ============================================================

def insert_batch(connection, chunks, vectors):

    if len(chunks) != len(vectors):

        raise ValueError(
            "Numero incorrecto de embeddings"
        )

    rows = []

    for chunk, vector in zip(chunks, vectors):

        validate_embedding(vector)

        metadata = {
            "index_version": "v2",
            "embedding_model": "qwen3-embedding:0.6b",
            "embedding_dimension": EMBEDDING_DIMENSION,
            "chunking": "structural",
            "max_chars": 1400,
            "overlap": 200,
            "generation_allowed": False,
        }

        rows.append((
            chunk["id"],
            chunk["source"],
            chunk["page"],
            chunk["text"],
            json.dumps(vector, allow_nan=False),

            chunk["chunk_number"],
            chunk["start_char"],
            chunk["end_char"],
            chunk["length"],

            chunk["section"],
            chunk["content_type"],
            chunk["dentition"],

            int(chunk["possible_table"]),
            chunk["verification_status"],

            json.dumps(
                metadata,
                ensure_ascii=False
            ),
        ))

    connection.executemany("""
        INSERT INTO chunks (
            id,
            source,
            page,
            text,
            vector,

            chunk_number,
            start_char,
            end_char,
            length,

            section,
            content_type,
            dentition,

            possible_table,
            verification_status,

            metadata
        )
        VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?
        )
    """, rows)

    connection.commit()


# ============================================================
# 7. INDEXACION PRINCIPAL
# ============================================================

def main():

    if DB_PATH.exists():

        raise FileExistsError(
            f"El indice ya existe: {DB_PATH}. "
            "No se sobrescribira."
        )

    if TEMP_DB_PATH.exists():

        raise FileExistsError(
            f"Existe una construccion anterior: "
            f"{TEMP_DB_PATH}. Revisala antes de continuar."
        )

    if not (DATA_DIR / "indice.sqlite3").exists():

        raise FileNotFoundError(
            "No se encuentra el indice V1"
        )

    print("\nPREPARANDO CORPUS V2\n")

    chunks = prepare_corpus()

    total = len(chunks)

    print("\nTOTAL FRAGMENTOS:", total)

    if total != EXPECTED_CHUNKS:

        raise ValueError(
            f"Se esperaban {EXPECTED_CHUNKS} fragmentos "
            f"pero se encontraron {total}"
        )

    unique_ids = len({
        chunk["id"]
        for chunk in chunks
    })

    if unique_ids != total:

        raise ValueError(
            "Identificadores duplicados"
        )

    print("IDENTIFICADORES UNICOS:", unique_ids)

    print("\nESTADOS DE VERIFICACION:")

    for status, count in Counter(
        chunk["verification_status"]
        for chunk in chunks
    ).most_common():

        print(status, ":", count)

    # Construccion en una base de datos temporal

    connection = sqlite3.connect(TEMP_DB_PATH)

    try:

        create_database(connection)

        print("\nGENERANDO EMBEDDINGS\n")

        for start in range(0, total, BATCH_SIZE):

            batch = chunks[
                start:start + BATCH_SIZE
            ]

            texts = [
                chunk["text"]
                for chunk in batch
            ]

            vectors = embed_texts(
                texts,
                is_query=False,
            )

            insert_batch(
                connection,
                batch,
                vectors,
            )

            completed = min(
                start + len(batch),
                total,
            )

            percentage = completed / total * 100

            print(
                f"INDEXADOS: {completed}/{total} "
                f"({percentage:.2f}%)",
                flush=True,
            )

        indexed = connection.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if indexed != total:

            raise RuntimeError(
                "Indexacion incompleta"
            )

        if integrity != "ok":

            raise RuntimeError(
                f"Error de integridad: {integrity}"
            )

    finally:

        connection.close()

    # Publicar el indice solamente cuando este completo

    if DB_PATH.exists():

        raise FileExistsError(
            "El indice V2 ya existe"
        )

    TEMP_DB_PATH.rename(DB_PATH)

    print("\n" + "=" * 70)
    print("INDEXACION V2 COMPLETADA")
    print("=" * 70)

    print("BASE DE DATOS:", DB_PATH)
    print("FRAGMENTOS:", indexed)
    print("DIMENSION:", EMBEDDING_DIMENSION)
    print("INTEGRIDAD:", integrity)

    print(
        "TAMANO MB:",
        round(
            DB_PATH.stat().st_size / 1024**2,
            2
        )
    )


if __name__ == "__main__":

    main()
