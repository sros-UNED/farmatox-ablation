"""
preparar_snapshot.py — extrae del DataFrame original el material de los 26
fármacos del ground truth, una sola vez.
==========================================================================

`medicamentos.pkl` pesa ~2,3 GB y contiene las 26 708 fichas del corpus. Este
script hace una única pasada y guarda sólo lo que necesita la matriz, de modo
que el resto de los scripts arrancan en segundo.

Columnas relevantes del DataFrame (notebook 2):

    nregistro        código de registro de CIMA (clave)
    HTML             HTML de la sección 4.8 tal como se descargó   → condición A
    TEXT48           respuesta cruda de la API; TEXT48["contenido"] es el HTML
    MARK             el mismo contenido convertido a Markdown       → condición B
    SECCIONES_FINAL  secciones ya segmentadas
    pactivos_lista   principios activos según el registro de CIMA
    INFOMED          metadatos, incluidos los códigos ATC

Por qué esto importa (y no descargar de CIMA)
---------------------------------------------
La condición A tiene que ser *el mismo texto* que se convirtió en árbol para la
condición C. Si se descargase hoy el HTML de la API, se estaría comparando la
ficha técnica de hoy contra el árbol construido en abril de 2026: las fichas se
actualizan, y cualquier diferencia de rendimiento entre A y C quedaría
confundida con el cambio de documento. El snapshot elimina ese problema de
raíz, y además hace la ablación reproducible sin red.

Uso
---
    python preparar_snapshot.py
    python preparar_snapshot.py --todos-los-codigos      # no sólo el GT

Salida
------
    representaciones/snapshot_gt.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from representaciones import codigos_ground_truth  # noqa: E402

RUTA_SNAPSHOT = config.DIR_REPR / "snapshot_gt.json"


def _html_de_fila(fila: pd.Series) -> str:
    """HTML de la sección 4.8, con TEXT48['contenido'] como respaldo."""
    h = fila.get("HTML")
    if isinstance(h, str) and h.strip():
        return h
    t = fila.get("TEXT48")
    if isinstance(t, dict):
        c = t.get("contenido")
        if isinstance(c, str):
            return c
    return ""


def _atc_de_fila(fila: pd.Series) -> list[str]:
    """Códigos ATC, útiles después para el análisis por clase terapéutica."""
    info = fila.get("INFOMED")
    if not isinstance(info, dict):
        return []
    atcs = info.get("atcs")
    if atcs is None:
        return []
    out = []
    for a in atcs:
        if isinstance(a, dict) and a.get("codigo"):
            out.append(str(a["codigo"]))
    return sorted(set(out))


def main() -> None:
    p = argparse.ArgumentParser(description="Extrae el snapshot de los fármacos del GT")
    p.add_argument("--todos-los-codigos", action="store_true",
                   help="Guarda las 26 708 fichas en lugar de sólo las del ground truth")
    a = p.parse_args()

    if not config.MEDICAMENTOS_PKL.exists():
        raise SystemExit(
            f"No encuentro {config.MEDICAMENTOS_PKL}.\n"
            "Indícalo con la variable de entorno MEDICAMENTOS_PKL."
        )

    print(f"Cargando {config.MEDICAMENTOS_PKL} (~2,3 GB, tarda un par de minutos) ...",
          flush=True)
    df = pd.read_pickle(config.MEDICAMENTOS_PKL)
    print(f"  {len(df):,} fichas, columnas: {list(df.columns)}")

    df["nregistro"] = df["nregistro"].astype(str).str.strip()

    if a.todos_los_codigos:
        sel = df
    else:
        codigos = codigos_ground_truth()
        sel = df[df["nregistro"].isin(codigos)]
        faltan = sorted(set(codigos) - set(sel["nregistro"]))
        print(f"  ground truth: {len(codigos)} códigos, encontrados {len(sel)}")
        if faltan:
            print(f"  [WARN] sin ficha en el DataFrame: {faltan}", file=sys.stderr)

    snapshot: dict = {
        "_meta": {
            "origen": config.ruta_publica(config.MEDICAMENTOS_PKL),
            "n_fichas_corpus": int(len(df)),
            "n_fichas_snapshot": int(len(sel)),
            **config.resumen(),
        }
    }

    for _, fila in sel.iterrows():
        cod = fila["nregistro"]
        html = _html_de_fila(fila)
        mark = fila.get("MARK") if isinstance(fila.get("MARK"), str) else ""
        pact = fila.get("pactivos_lista")
        snapshot[cod] = {
            "html": html,
            "mark": mark,
            "pactivos_cima": list(pact) if isinstance(pact, (list, tuple)) else [],
            "atc": _atc_de_fila(fila),
            "n_chars_html": len(html),
            "n_chars_mark": len(mark),
        }

    with open(RUTA_SNAPSHOT, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False)

    tam_html = [v["n_chars_html"] for k, v in snapshot.items() if k != "_meta"]
    tam_mark = [v["n_chars_mark"] for k, v in snapshot.items() if k != "_meta"]
    vacios = sum(1 for t in tam_html if t == 0)
    print(f"\nSnapshot: {len(tam_html)} fichas -> {RUTA_SNAPSHOT}")
    print(f"  HTML  mediana={int(pd.Series(tam_html).median()):>7,}  max={max(tam_html):>7,}  vacíos={vacios}")
    print(f"  MARK  mediana={int(pd.Series(tam_mark).median()):>7,}  max={max(tam_mark):>7,}")
    print(f"\nCorpus completo: {len(df):,} fichas "
          f"(el artículo dice «approximately 27,000»; esta es la cifra exacta).")


if __name__ == "__main__":
    main()
