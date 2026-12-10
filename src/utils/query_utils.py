
import re
import unicodedata


def normalize_text(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(char) != "Mn"
    )


TOPICS = {
    "antibioterapia": [
        "antibiotic",
        "amoxicilina",
        "clavulanico",
        "azitromicina",
        "clindamicina",
        "metronidazol",
    ],
    "farmacologia": [
        "medicamento",
        "dosis",
        "posologia",
        "ibuprofeno",
        "paracetamol",
        "antiinflamatorio",
        "analgesico",
    ],
    "traumatologia": [
        "traumatismo",
        "golpe",
        "avulsion",
        "extrusion",
        "intrusion",
        "luxacion",
        "fractura",
        "reimplante",
        "ferulizacion",
    ],
    "caries": [
        "caries",
        "dentina",
        "obturacion",
        "pulpitis",
        "pulpotomia",
        "restauracion",
    ],
    "cirugia_bucal": [
        "tercer molar",
        "terceros molares",
        "muela del juicio",
        "pieza incluida",
        "diente incluido",
        "exodoncia",
        "cordal",
    ],
}


def classify_query(question: str) -> dict:

    text = normalize_text(question)

    topics = [
        topic
        for topic, keywords in TOPICS.items()
        if any(keyword in text for keyword in keywords)
    ]

    pediatric = any(
        term in text
        for term in [
            "nino", "nina", "pediatr",
            "infantil", "lactante", "adolescente"
        ]
    )

    adult = "adulto" in text or "adulta" in text

    if pediatric and adult:
        population = "comparativa"
    elif pediatric:
        population = "pediatrica"
    elif adult:
        population = "adulta"
    else:
        population = None

    temporary = "temporal" in text or "de leche" in text
    permanent = "permanente" in text

    if temporary and permanent:
        dentition = "comparativa"
    elif temporary:
        dentition = "temporal"
    elif permanent:
        dentition = "permanente"
    elif "mixta" in text:
        dentition = "mixta"
    else:
        dentition = None

    weight_match = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(?:kg\b|kilos?\b)",
        text
    )

    weight = (
        float(weight_match.group(1).replace(",", "."))
        if weight_match
        else None
    )

    pharmacological = any(
        topic in topics
        for topic in ["antibioterapia", "farmacologia"]
    )

    return {
        "topics": topics,
        "population": population,
        "dentition": dentition,
        "weight_kg": weight,
        "pharmacological": pharmacological,
        "clinical_scope": "odontologia" if topics else None,
    }
def check_ambiguity(
    question: str,
    classification: dict
) -> str | None:

    topics = classification["topics"]
    text = normalize_text(question)

    # Consulta no clasificada
    if not topics:
        return (
            "No he podido identificar una temática "
            "odontológica. Reformula la pregunta."
        )

    # Consulta farmacológica con peso o edad concreta
    age_detected = re.search(
        r"\d+\s*(?:anos|meses)\b",
        text
    )

    if classification["pharmacological"]:

        if (
            classification["weight_kg"] is not None
            or age_detected
        ):
            return (
                "No se calculan pautas farmacológicas "
                "personalizadas. Reformula la consulta "
                "como una pregunta documental general "
                "sobre un medicamento y su indicación."
            )

    # Traumatismo sin especificar dentición
    if "traumatologia" in topics:

        if classification["dentition"] is None:

            return (
                "Especifica si la consulta se refiere "
                "a dentición temporal o permanente."
            )

    return None

def rewrite_query(
    question: str,
    classification: dict
) -> str:

    topics = classification["topics"]
    text = normalize_text(question)

    rewritten = question.strip()

    if "caries" in topics:

        if "no profunda" in text or "superficial" in text:

            rewritten += (
                ". Prevención y tratamiento conservador "
                "de lesiones cariosas no profundas."
            )

        elif "profund" in text:

            rewritten += (
                ". Recomendaciones clínicas, criterios "
                "diagnósticos y estrategias de tratamiento "
                "de caries profundas."
            )

        else:

            rewritten += (
                ". Prevención, diagnóstico y tratamiento "
                "de lesiones cariosas."
            )

    if "traumatologia" in topics:

        rewritten += (
            ". Protocolo de actuación, manejo de urgencia "
            "y seguimiento del traumatismo dental."
        )

    if "antibioterapia" in topics:

        rewritten += (
            ". Indicaciones y contraindicaciones de "
            "antibioterapia en patología odontológica."
        )

    if "farmacologia" in topics:

        rewritten += (
            ". Información farmacológica, indicaciones "
            "y precauciones según fuentes oficiales."
        )

    if "cirugia_bucal" in topics:

        rewritten += (
            ". Recomendaciones clínicas, indicaciones "
            "y contraindicaciones quirúrgicas."
        )

    return rewritten