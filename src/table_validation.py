
import re
import hashlib

from query_utils import normalize_text


# ============================================================
# 1. DOCUMENTOS FARMACOLOGICOS
# ============================================================

PHARMACOLOGICAL_SOURCES = {
    "Tabla-dosis-antibióticos-pediatria.-v1.0..pdf",
    "Guia_Antibiotico_Pediatria_paginas_38_39.pdf",
}


# ============================================================
# 2. IDENTIFICADOR UNICO DE TABLA
# ============================================================

def generate_table_id(table: dict) -> str:

    value = (
        f"{table['source']}:"
        f"{table['page']}:"
        f"{table['strategy']}:"
        f"{table['table_number']}:"
        f"{table['bbox']}"
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


# ============================================================
# 3. EVALUACION ESTRUCTURAL
# ============================================================

def evaluate_table(table: dict) -> dict:

    item = table.copy()

    stats = table["statistics"]

    rows = stats["rows"]
    columns = stats["columns"]
    fill_ratio = stats["fill_ratio"]

    cells = table["cells"]

    text = "\n".join(
        cell
        for row in cells
        for cell in row
        if cell
    )

    normalized = normalize_text(text)

    issues = []

    # Comprobar estrategia

    if table["strategy"] == "text":

        issues.append(
            "estrategia_text_no_validada"
        )

    # Comprobar dimensiones

    if columns > 8:

        issues.append(
            "estructura_columnas_compleja"
        )

    if rows < 3:

        issues.append(
            "pocas_filas"
        )

    # Comprobar densidad de contenido

    if fill_ratio < 0.35:

        issues.append(
            "baja_densidad_de_celdas"
        )

    # Detectar caracteres sin decodificar

    if re.search(r"\(cid:\d+\)", text):

        issues.append(
            "caracteres_cid_sin_resolver"
        )

    # Detectar posibles celdas combinadas

    null_cells = sum(
        cell is None
        for row in cells
        for cell in row
    )

    if null_cells:

        issues.append(
            "posibles_celdas_combinadas"
        )

    # Detectar informacion farmacologica

    pharmacological = (
        table["source"] in PHARMACOLOGICAL_SOURCES
        or bool(
            re.search(
                r"\b(?:mg|ui|g)\s*/\s*kg\b",
                normalized
            )
        )
        or "dosis maxima" in normalized
        or "posologia" in normalized
    )

    if pharmacological:

        issues.append(
            "requiere_validacion_farmacologica"
        )

    # Determinar estado de revision

    if table["strategy"] == "text":

        status = "excluida_automaticamente"

    elif pharmacological:

        status = "revision_farmacologica"

    elif issues:

        status = "revision_estructural"

    else:

        status = "candidata_revision_visual"

    # Generar identificador

    item["table_id"] = generate_table_id(table)

    # Guardar resultados de validacion

    item["validation"] = {
        "status": status,
        "issues": issues,
        "null_cells": null_cells,
        "pharmacological": pharmacological,
        "manual_verified": False,
        "indexable": False,
    }

    return item


# ============================================================
# 4. VALIDAR TODOS LOS CANDIDATOS
# ============================================================

def validate_tables(tables: list[dict]) -> list[dict]:

    return [
        evaluate_table(table)
        for table in tables
    ]
