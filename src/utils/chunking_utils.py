
import re
import hashlib

from query_utils import normalize_text
from document_utils import classify_chunk


# ============================================================
# 1. CONFIGURACION DEL CHUNKING
# ============================================================

DEFAULT_MAX_CHARS = 1400
DEFAULT_OVERLAP = 200
DEFAULT_MIN_CHARS = 400


# ============================================================
# 2. DETECTAR POSIBLES SECCIONES
# ============================================================

SECTION_TERMS = [
    "recomendaciones clinicas",
    "clinical recommendations",
    "tratamiento",
    "seguimiento",
    "diagnostico",
    "metodologia",
    "methodology",
    "manejo empirico",
    "indicaciones",
    "contraindicaciones",
    "evaluacion y sintesis de la evidencia",
    "elaboracion de las conclusiones",
    "glosario",
    "glossary",
    "bibliografia",
    "references",
    "purpose",
    "background",
    "recommendations",
]


def detect_section(text: str) -> str | None:

    lines = text.splitlines()

    for line in lines:

        line = line.strip()

        if not line or len(line) > 160:
            continue

        normalized = normalize_text(line)

        normalized = re.sub(
            r"^\d+(?:\.\d+)*[.)]?\s*",
            "",
            normalized,
        )

        if normalized in SECTION_TERMS:
            return line

        if re.match(
            r"^(?:tabla|table)\s+\d+",
            normalized,
        ):
            return line

    return None


# ============================================================
# 3. DETECTAR POSIBLE CONTENIDO TABULAR
# ============================================================

def detect_table(text: str) -> bool:

    normalized = normalize_text(text)

    if re.search(
        r"\b(?:tabla|table)\s+\d+",
        normalized,
    ):
        return True

    table_indicators = [
        "pronostico favorable",
        "pronostico desfavorable",
        "hallazgos clinicos",
        "hallazgos radiograficos",
    ]

    matches = sum(
        term in normalized
        for term in table_indicators
    )

    return matches >= 2


# ============================================================
# 4. ENCONTRAR UN PUNTO DE CORTE
# ============================================================

def find_split_position(
    text: str,
    start: int,
    max_chars: int,
    min_chars: int,
) -> int:

    end = min(
        start + max_chars,
        len(text),
    )

    if end == len(text):
        return end

    minimum = start + min_chars

    # Prioridad 1: final de parrafo

    position = text.rfind(
        "\n\n",
        minimum,
        end,
    )

    if position != -1:
        return position + 2

    # Prioridad 2: final de oracion

    window = text[start:end]

    sentence_ends = list(
        re.finditer(
            r"[.!?](?=\s)",
            window,
        )
    )

    valid_ends = [
        start + match.end()
        for match in sentence_ends
        if start + match.end() >= minimum
    ]

    if valid_ends:
        return valid_ends[-1]

    # Prioridad 3: final de linea

    position = text.rfind(
        "\n",
        minimum,
        end,
    )

    if position != -1:
        return position + 1

    # Prioridad 4: espacio entre palabras

    position = text.rfind(
        " ",
        start + 1,
        end,
    )

    if position != -1:
        return position + 1

    # Evitar cortar palabras largas

    match = re.search(
        r"\s",
        text[end:],
    )

    if match:
        return end + match.end()

    return len(text)


# ============================================================
# 5. CALCULAR SOLAPAMIENTO SIN CORTAR PALABRAS
# ============================================================

def calculate_next_start(
    text: str,
    current_start: int,
    end: int,
    overlap: int,
) -> int:

    if overlap == 0:
        return end

    target = max(
        current_start + 1,
        end - overlap,
    )

    while (
        target < end
        and not text[target - 1].isspace()
        and not text[target].isspace()
    ):
        target += 1

    while target < end and text[target].isspace():
        target += 1

    return target


# ============================================================
# 6. CHUNKING ESTRUCTURAL DE UNA PAGINA
# ============================================================

def structural_chunking(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[dict]:

    if not text.strip():
        return []

    if not 0 <= overlap < min_chars <= max_chars:

        raise ValueError(
            "Debe cumplirse: "
            "0 <= overlap < min_chars <= max_chars"
        )

    chunks = []

    start = 0

    page_section = detect_section(text)
    page_has_table = detect_table(text)

    while start < len(text):

        end = find_split_position(
            text=text,
            start=start,
            max_chars=max_chars,
            min_chars=min_chars,
        )

        raw_chunk = text[start:end]

        chunk_text = raw_chunk.strip()

        if chunk_text:

            chunk_metadata = classify_chunk(
                chunk_text
            )

            section = detect_section(chunk_text)

            chunks.append({
                "text": chunk_text,
                "start_char": start,
                "end_char": end,
                "length": len(chunk_text),
                "section": section or page_section,
                "possible_table": (
                    page_has_table
                    or detect_table(chunk_text)
                ),
                "content_type": (
                    chunk_metadata["content_type"]
                ),
                "dentition": (
                    chunk_metadata["dentition"]
                ),
            })

        if end >= len(text):
            break

        next_start = calculate_next_start(
            text=text,
            current_start=start,
            end=end,
            overlap=overlap,
        )

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


# ============================================================
# 7. GENERAR IDENTIFICADORES DE FRAGMENTOS
# ============================================================

def generate_chunk_id(
    source: str,
    page: int,
    chunk_number: int,
    text: str,
) -> str:

    value = (
        f"v2:{source}:{page}:"
        f"{chunk_number}:{text}"
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


# ============================================================
# 8. PROCESAR PAGINAS LIMPIAS
# ============================================================

def chunk_processed_pages(
    processed_pages: list[dict],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[dict]:

    results = []

    for page in processed_pages:

        if not page["indexable"]:
            continue

        chunks = structural_chunking(
            text=page["cleaned_text"],
            max_chars=max_chars,
            overlap=overlap,
            min_chars=min_chars,
        )

        for number, chunk in enumerate(
            chunks,
            start=1,
        ):

            item = chunk.copy()

            item["source"] = page["source"]
            item["page"] = page["page"]
            item["chunk_number"] = number

            item["id"] = generate_chunk_id(
                source=page["source"],
                page=page["page"],
                chunk_number=number,
                text=item["text"],
            )

            results.append(item)

    return results
