#!/usr/bin/env bash
# Plataforma local Dental AI (Knowledge + Vision) en http://127.0.0.1:8502
set -eu
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/src/utils${PYTHONPATH:+:$PYTHONPATH}"
PY="${DENTAL_PYTHON:-python3}"
"$PY" src/local_services.py || echo "Aviso: no se pudo preparar Ollama; el frontend abrirá igualmente."
exec "$PY" -m streamlit run src/platform_app.py --server.address 127.0.0.1 --server.port 8502 \
  --server.maxUploadSize 10 --browser.gatherUsageStats false "$@"
