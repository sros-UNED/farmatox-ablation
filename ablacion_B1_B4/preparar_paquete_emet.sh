#!/usr/bin/env bash
# Construye el paquete autocontenido que se sube a emet.
#
#   bash preparar_paquete_emet.sh
#
# No incluye medicamentos.pkl (2,3 GB) porque no hace falta: las entradas de
# las cuatro condiciones ya están congeladas en representaciones/*.json, que es
# justo lo que garantiza que emet procese EXACTAMENTE el mismo texto que gpt-4o.
set -euo pipefail
cd "$(dirname "$0")"
DESTINO="${1:-$HOME/farmatox_abl_emet.tar.gz}"

for f in representaciones/A.json representaciones/B.json \
         representaciones/Cp.json representaciones/C.json; do
  [[ -f "$f" ]] || { echo "Falta $f. Ejecuta antes preparar_snapshot.py"; exit 1; }
done

tar czf "$DESTINO" \
    --exclude='__pycache__' \
    config.py ejecutar_celda.py agregar_matriz.py evaluar_celda.py \
    baselines.py representaciones.py preparar_snapshot.py \
    vendor/ \
    representaciones/A.json representaciones/B.json \
    representaciones/Cp.json representaciones/C.json \
    emet/ README.md NOTAS_HALLAZGOS.md

echo "-> $DESTINO"
du -h "$DESTINO"
echo
echo "Súbelo con:"
echo "  scp $DESTINO emet:~/"
