
import re
import unicodedata

from pathlib import Path
from pypdf import PdfReader

from query_utils import normalize_text


# ============================================================
# 1. ENCABEZADOS EDITORIALES IDENTIFICADOS EN LA AUDITORIA
# ============================================================

EDITORIAL_HEADERS = {
    "Deep_Caries_Management_Guideline.pdf": [
        "Deep Caries Management – EFCD-ESE-ORCA "
        "S3-Level Clinical Practice Guideline",
    ],

    "GPC-3M-2023-Actualizacion.pdf": [
        "DIAGNÓSTICO E INDICACIONES PARA LA "
        "EXTRACCIÓN DE LOS TERCEROS MOLARES",
        "Actualización 2023",
    ],

    "Tabla-dosis-antibióticos-pediatria.-v1.0..pdf": [
        "SEIP: Dosis de antibióticos. "
        "Versión 1.0 – 15/03/2021",
    ],

    "bp_antibiotictherapy-2.pdf": [
        "BEST PRACTICES: USE OF ANTIBIOTIC THERAPY",
    ],
}


# ============================================================
# 2. POSIBLES PORTADAS IDENTIFICADAS
# ============================================================

COVER_PAGES = {
    "Deep_Caries_Management_Guideline.pdf": {1},
    "GPC-3M-2023-Actualizacion.pdf": {1},
}


# ============================================================
# 3. VOCABULARIO PARA CORREGIR PALABRAS FRAGMENTADAS
# ============================================================

SAFE_JOIN_WORDS = {
    "recomendacion",
    "recomendaciones",
    "extraccion",
    "extracciones",
    "inclusion",
    "paciente",
    "pacientes",
    "tratamiento",
    "tratamientos",
    "diagnostico",
    "indicacion",
    "indicaciones",
    "contraindicaciones",
    "complicaciones",
    "quirurgico",
    "quirurgica",
    "quirurgicos",
    "quirurgicas",
    "mandibular",
    "mandibulares",
    "odontologia",
    "odontologico",
    "odontologica",
    "bibliografia",
    "clinicamente",
    "evaluacion",
    "intervencion",
    "intervenciones",
    "investigacion",
    "profesional",
    "profesionales",
    "addressed",
    "appropriate",
    "recommendations",
    "recommendation",
    "treatment",
    "conservative",
    "antibiotics",
    "antimicrobial",
}


# ============================================================
# 4. NORMALIZACION UNICODE
# ============================================================

def normalize_document_text(text: str) -> str:

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Espacios no separables

    text = text.replace("\u00a0", " ")
    text = text.replace("\u202f", " ")

    # Espacios invisibles

    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    # Ligaduras tipograficas

    text = text.replace("ﬁ", "fi")
    text = text.replace("ﬂ", "fl")
    text = text.replace("ﬀ", "ff")
    text = text.replace("ﬃ", "ffi")
    text = text.replace("ﬄ", "ffl")

    return text


# ============================================================
# 5. COMPARACION DE ENCABEZADOS
# ============================================================

def normalize_line(line: str) -> str:

    line = normalize_text(line)

    line = re.sub(
        r"\s+",
        " ",
        line
    ).strip()

    return line


# ============================================================
# 6. ELIMINACION DE ENCABEZADOS CONOCIDOS
# ============================================================

def remove_editorial_headers(
    text: str,
    source: str,
) -> tuple[str, list[str]]:

    known_headers = {
        normalize_line(header)
        for header in EDITORIAL_HEADERS.get(
            source,
            []
        )
    }

    lines = text.splitlines()

    nonempty_positions = [
        index
        for index, line in enumerate(lines)
        if line.strip()
    ]

    # Solo buscar en los extremos de la pagina

    edge_positions = set(
        nonempty_positions[:5]
        + nonempty_positions[-5:]
    )

    cleaned_lines = []
    removed = []

    for index, line in enumerate(lines):

        normalized = normalize_line(line)

        if (
            index in edge_positions
            and normalized in known_headers
        ):

            removed.append(line.strip())

            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines), removed


# ============================================================
# 7. CORRECCION CONSERVADORA DE PALABRAS
# ============================================================

def repair_broken_words(
    text: str,
) -> tuple[str, list[dict]]:

    corrections = []

    pattern = re.compile(
        r"([^\W\d_]{2,})[ \t]*-[ \t]*"
        r"\n[ \t]*([^\W\d_]{2,})",
        flags=re.UNICODE,
    )

    def replace_match(match):

        left = match.group(1)
        right = match.group(2)

        joined = left + right

        normalized = normalize_text(joined)

        if normalized in SAFE_JOIN_WORDS:

            corrections.append({
                "original": match.group(0),
                "corrected": joined,
            })

            return joined

        # Si no reconocemos la palabra, conservarla

        return match.group(0)

    repaired = pattern.sub(
        replace_match,
        text
    )

    return repaired, corrections


# ============================================================
# 8. NORMALIZACION DE ESPACIOS
# ============================================================

def clean_whitespace(text: str) -> str:

    lines = [
        line.rstrip()
        for line in text.splitlines()
    ]

    text = "\n".join(lines)

    # Conservar separacion entre parrafos

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# 9. PROCESAMIENTO DE UNA PAGINA
# ============================================================

def clean_page(
    text: str,
    source: str,
    page: int,
) -> dict:

    original_text = text

    is_empty = not text.strip()

    is_cover = page in COVER_PAGES.get(
        source,
        set()
    )

    # Normalizar caracteres

    text = normalize_document_text(text)

    # Eliminar encabezados editoriales

    text, removed_headers = (
        remove_editorial_headers(
            text,
            source
        )
    )

    # Reparar palabras cortadas

    text, corrections = repair_broken_words(
        text
    )

    # Limpiar espacios

    text = clean_whitespace(text)

    return {
        "source": source,
        "page": page,
        "original_text": original_text,
        "cleaned_text": text,
        "is_empty": is_empty,
        "is_cover": is_cover,
        "original_chars": len(original_text),
        "cleaned_chars": len(text),
        "removed_headers": removed_headers,
        "word_corrections": corrections,
        "indexable": bool(text) and not is_cover,
    }


# ============================================================
# 10. PROCESAMIENTO DE UN DOCUMENTO COMPLETO
# ============================================================

def process_pdf(pdf_path: Path) -> list[dict]:

    reader = PdfReader(str(pdf_path))

    processed_pages = []

    for page_num, page in enumerate(
        reader.pages,
        start=1,
    ):

        text = page.extract_text() or ""

        result = clean_page(
            text=text,
            source=pdf_path.name,
            page=page_num,
        )

        processed_pages.append(result)

    return processed_pages
