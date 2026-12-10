
import re

from pathlib import Path
from typing import Any

import pdfplumber


# ============================================================
# 1. CONFIGURACIONES DE DETECCION
# ============================================================

TABLE_STRATEGIES = {
    "lines": {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
    },

    "text": {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "min_words_vertical": 3,
        "min_words_horizontal": 1,
    },
}


# ============================================================
# 2. LIMPIEZA CONSERVADORA DE CELDAS
# ============================================================

def clean_cell(cell: Any) -> str | None:

    if cell is None:
        return None

    text = str(cell)

    text = text.replace("\u00a0", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    return text.strip()


# ============================================================
# 3. NORMALIZAR FILAS
# ============================================================

def normalize_table(
    table: list,
) -> list[list[str | None]]:

    rows = []

    for row in table:

        cleaned_row = [
            clean_cell(cell)
            for cell in row
        ]

        if any(cell for cell in cleaned_row):

            rows.append(cleaned_row)

    return rows


# ============================================================
# 4. ESTADISTICAS DE UNA TABLA
# ============================================================

def table_statistics(rows: list) -> dict:

    row_count = len(rows)

    column_count = max(
        (len(row) for row in rows),
        default=0,
    )

    total_cells = row_count * column_count

    filled_cells = sum(
        bool(cell)
        for row in rows
        for cell in row
    )

    fill_ratio = (
        filled_cells / total_cells
        if total_cells
        else 0.0
    )

    return {
        "rows": row_count,
        "columns": column_count,
        "total_cells": total_cells,
        "filled_cells": filled_cells,
        "fill_ratio": round(fill_ratio, 4),
    }


# ============================================================
# 5. DETECTAR TABLAS EN UNA PAGINA
# ============================================================

def extract_page_tables(
    page,
    source: str,
    page_number: int,
    strategy: str = "lines",
) -> list[dict]:

    if strategy not in TABLE_STRATEGIES:

        raise ValueError(
            f"Estrategia desconocida: {strategy}"
        )

    settings = TABLE_STRATEGIES[strategy]

    detected_tables = page.find_tables(
        table_settings=settings
    )

    results = []

    for number, table in enumerate(
        detected_tables,
        start=1,
    ):

        raw_rows = table.extract()

        rows = normalize_table(raw_rows)

        statistics = table_statistics(rows)

        # Descartar candidatos sin estructura minima

        if (
            statistics["rows"] < 2
            or statistics["columns"] < 2
        ):
            continue

        results.append({
            "source": source,
            "page": page_number,
            "table_number": number,
            "strategy": strategy,
            "bbox": list(table.bbox),
            "raw_cells": raw_rows,
            "cells": rows,
            "statistics": statistics,
            "verification_status": "pendiente",
        })

    return results


# ============================================================
# 6. EXTRAER TABLAS DE UN PDF
# ============================================================

def extract_pdf_tables(
    pdf_path: Path,
    strategy: str = "lines",
) -> list[dict]:

    results = []

    with pdfplumber.open(pdf_path) as pdf:

        for page_number, page in enumerate(
            pdf.pages,
            start=1,
        ):

            tables = extract_page_tables(
                page=page,
                source=pdf_path.name,
                page_number=page_number,
                strategy=strategy,
            )

            results.extend(tables)

    return results
