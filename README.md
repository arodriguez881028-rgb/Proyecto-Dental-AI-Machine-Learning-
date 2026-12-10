# Dental AI

Plataforma **local y educativa** de asistencia documental odontológica con dos módulos independientes:

- **Knowledge** — RAG sobre 9 guías/protocolos: recuperación híbrida (léxica FTS5 + embeddings, RRF, reranking), documento y página
  verificables, validación de evidencia, y **abstención** cuando no hay respaldo suficiente. La generación clínica está desactivada.
- **Vision** — detección de patologías (YOLOv8s, 4 clases) sobre panorámicas, en CPU, sin guardar ni transmitir imágenes.

> ⚠️ **No es un dispositivo médico ni un sistema clínicamente validado.** No diagnostica, prescribe ni calcula pautas.
> Las etiquetas de evaluación son provisionales (asistidas por IA), sin verificación humana especializada.

![Plataforma](resources/img/frontend_home.jpg)

## Qué demuestra el proyecto

- Diferencia **relevancia, compatibilidad, entailment y suficiencia**, y no autoriza generación por similitud o score.
- Evaluación honesta: se conservan los resultados negativos. Por ejemplo, en 150 pares del *challenge* (85 determinados) los
  validadores V2/V3 tienen precisión 1,00 pero recall 0,62; ninguno detecta las 15 incompatibilidades de fuente.
- Generación clínica **NO-GO**: 0/8 y 1/9 positivos utilizables en Oracle/Retrieved.
- Vision: mAP50:95 0,7672 en 50 panorámicas públicas **potencialmente vistas en entrenamiento** (no es validación independiente).

Resultados y límites completos: [`docs/EVALUATION.md`](docs/EVALUATION.md), [`docs/SAFETY.md`](docs/SAFETY.md),
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/DATA_CARD.md`](docs/DATA_CARD.md) y la memoria [`src/memoria.ipynb`](src/memoria.ipynb).

## Estructura

```
src/                 código de la aplicación y de los experimentos
  utils/             módulos auxiliares (evidencia, consultas, chunking, tablas, citas...)
  data/              manifiesto de PDFs, metadatos y consultas de ejemplo (sin PDFs ni índices)
  notebooks/         notebooks de evaluación (RAG y Vision)
  evaluation/        scripts, métricas y figuras de la evaluación
  model/production/  modelo YOLO elegido (best.pt) + argumentos y curva de entrenamiento
  tests/             pruebas automatizadas
  memoria.ipynb      memoria del proyecto
docs/                tarjetas de datos/modelo, seguridad, arquitectura, estado
resources/           imágenes, presentación y guion de defensa
```

## Instalación y ejecución

Requisitos: Python (probado con 3.14 en macOS ARM64), [Ollama](https://ollama.com) con `qwen3-embedding:0.6b`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # no contiene secretos; Bedrock/AWS viene desactivado
ollama pull qwen3-embedding:0.6b
```

1. **Corpus:** copia tus PDFs a `src/data/protocolos/` (hashes en `src/data/protocolos_manifest.json`) y reindexa con `src/index_v2.py` (ver `docs/ARCHITECTURE.md`; cada script se lanza con `PYTHONPATH=src:src/utils`). Sin índice, Knowledge no devuelve fragmentos.
2. **Plataforma:** `./run_platform.sh` → <http://127.0.0.1:8502> (Inicio, Knowledge, Vision, evaluación, arquitectura).
3. **Vision (entorno aislado):** `python3 -m venv .runtime/vision_env && .runtime/vision_env/bin/pip install -r requirements-vision.txt`
   (o `DENTAL_VISION_PYTHON=/ruta/a/python`). Acepta PNG/JPEG ≤ 10 MB y ≤ 16 MP.
4. **Pruebas:** `pip install pytest && pytest` (varias requieren el corpus/índices locales; el holdout reservado no se publica).

Todos los módulos se importan por nombre plano, por eso se usa `PYTHONPATH=src:src/utils` (ya configurado en `run_platform.sh` y `pytest.ini`).

## Estado verificado y limitaciones

- La instalación limpia y la suite de 58 pruebas de ese momento se verificaron en el proyecto original (ver `docs/PROJECT_STATUS.md`).
  **Este árbol de publicación se reorganizó y no se ha vuelto a ejecutar** la suite desde un clon limpio: pasa compilación e
  importaciones locales, pero ejecútala antes de fiarte.
- Sin corpus ni índices el módulo Knowledge no es funcional; Vision funciona con los pesos incluidos y el entorno de `requirements-vision.txt`.
- El checkpoint YOLO es un modelo recibido de un compañero; su código/dataset de entrenamiento no se recuperaron.
- La validación clínica especializada es requisito obligatorio antes de cualquier uso clínico real.

## Licencias y datos

El corpus son guías de terceros (no incluidas). Las imágenes DENTEX son CC BY 4.0 (no incluidas). Falta decidir una licencia para el
código propio (`LICENSE`); hasta entonces se aplican todos los derechos reservados por defecto.
