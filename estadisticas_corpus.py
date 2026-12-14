#!/usr/bin/env python
"""
estadisticas_corpus.py — calcula las cifras del corpus que da el artículo a
partir de los datos archivados en Zenodo (python descargar_datos.py).

    python estadisticas_corpus.py                # carpeta de datos por defecto
    python estadisticas_corpus.py --datos /ruta

Lee tres ficheros de la carpeta de datos (FARMATOX_OUTPUTS o salidas_pipeline/):

    resultado_medicamento_preprocesado_parquet   snapshot de CIMA de abril de 2026
    secciones_con_consenso_OK.json               andamiaje de la sección 4.8
    salida_70b/                                  extracción con Llama 3.3 70B

y escribe tres bloques de cifras, cada una con la definición que usa:

1. Snapshot. Estado de la autorización según INFOMED.estado de CIMA: revocado
   si tiene fecha de revocación, suspendido si tiene fecha de suspensión, y
   autorizado en otro caso. Comercializado: INFOMED.comerc. Sección 4.8
   estructurada: la ficha técnica (docs, tipo 1) tiene secc = true. Número de
   principios activos: longitud de pactivos_lista.
2. Andamiaje. Fichas con árbol de la sección 4.8 no vacío y, de ellas, las
   comercializadas (campo comercializado del JSON): el conjunto que procesó el 70B.
3. Extracción con Llama 3.3 70B. Las reacciones de cada árbol se cuentan una vez
   por medicamento que lo comparte (mapa_nregistro_hash.json). Términos distintos:
   en minúsculas y sin tildes.

Necesita pyarrow (requirements-pipeline.txt). Solo lee; no escribe nada.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent


def carpeta_de_datos(destino: str | None) -> Path:
    """La misma regla que descargar_datos.py, pipeline/rutas.py y ablacion_B1_B4/config.py."""
    if destino:
        return Path(destino).expanduser()
    env = Path(os.getenv("FARMATOX_ENV", REPO / ".env"))
    if "FARMATOX_OUTPUTS" not in os.environ and env.exists():
        for linea in env.read_text(encoding="utf-8").splitlines():
            clave, _, valor = linea.partition("=")
            if clave.strip() == "FARMATOX_OUTPUTS" and valor.strip():
                os.environ["FARMATOX_OUTPUTS"] = valor.strip().strip("'\"")
    return Path(os.getenv("FARMATOX_OUTPUTS", REPO / "salidas_pipeline")).expanduser()


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f} %" if b else "—"


def snapshot(datos: Path) -> None:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ruta = datos / "resultado_medicamento_preprocesado_parquet"
    t = pq.read_table(ruta, columns=["nregistro", "INFOMED.estado.rev", "INFOMED.estado.susp",
                                     "INFOMED.comerc", "INFOMED.docs", "pactivos_lista"])
    rev = t.column(1).is_valid().to_pylist()
    susp = t.column(2).is_valid().to_pylist()
    comerc = [bool(x) for x in t.column(3).to_pylist()]
    docs = t.column(4).to_pylist()
    n_pa = [x or 0 for x in pc.list_value_length(t.column(5)).to_pylist()]
    n = t.num_rows
    del t

    estado = ["revocado" if r else "suspendido" if s else "autorizado" for r, s in zip(rev, susp)]
    seccionada = [any(d.get("tipo") == 1 and d.get("secc") for d in (x or [])) for x in docs]
    cuenta = collections.Counter(estado)
    aut = [k for k in range(n) if estado[k] == "autorizado"]
    com = [k for k in aut if comerc[k]]
    sec = [k for k in com if seccionada[k]]
    varios = lambda ks: sum(n_pa[k] >= 2 for k in ks)

    print("1. SNAPSHOT DE CIMA (abril de 2026)")
    print(f"   fichas                                        {n:>7,}")
    print(f"   con un solo principio activo                  {sum(x == 1 for x in n_pa):>7,}  ({pct(sum(x == 1 for x in n_pa), n)})")
    for e in ("autorizado", "revocado", "suspendido"):
        print(f"   {e:<44}  {cuenta[e]:>7,}  ({pct(cuenta[e], n)})")
    print(f"   autorizadas y comercializadas                 {len(com):>7,}  ({pct(len(com), len(aut))} de las autorizadas)")
    print(f"     con dos o más principios activos            {varios(com):>7,}  ({pct(varios(com), len(com))})")
    print(f"     con la sección 4.8 estructurada en CIMA     {len(sec):>7,}  ({pct(len(sec), len(com))})")
    print(f"     sin ella                                    {len(com) - len(sec):>7,}")
    print(f"     estructuradas con dos o más principios      {varios(sec):>7,}  ({pct(varios(sec), len(sec))})")


def andamiaje(datos: Path) -> None:
    with open(datos / "secciones_con_consenso_OK.json", encoding="utf-8") as f:
        fichas = json.load(f)
    con_arbol = [v for v in fichas.values() if v.get("arbol_contenido")]
    procesadas = [v for v in con_arbol if v.get("comercializado")]
    varios = sum(1 for v in procesadas if (v.get("num_activos") or 0) >= 2)
    print("\n2. ANDAMIAJE DE LA SECCIÓN 4.8")
    print(f"   fichas                                        {len(fichas):>7,}")
    print(f"   con árbol no vacío                            {len(con_arbol):>7,}")
    print(f"     de ellas, comercializadas (procesadas)      {len(procesadas):>7,}")
    print(f"       con dos o más principios activos          {varios:>7,}  ({pct(varios, len(procesadas))})")


def sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def extraccion_70b(datos: Path) -> None:
    carpeta = datos / "salida_70b"
    mapa = json.load(open(carpeta / "mapa_nregistro_hash.json", encoding="utf-8"))
    medicamentos_por_arbol = collections.Counter(mapa.values())
    ficheros = sorted((carpeta / "resultados").glob("*.json"))
    truncados = vacios = declaraciones = 0
    terminos: set[str] = set()
    sistema, frecuencia = collections.Counter(), collections.Counter()
    for fichero in ficheros:
        r = json.load(open(fichero, encoding="utf-8"))
        peso = medicamentos_por_arbol.get(r["hash"], 0)
        truncados += bool((r.get("telemetria") or {}).get("truncado"))
        vacios += r.get("n_reacciones", 0) == 0
        for reac in r.get("reacciones") or []:
            declaraciones += peso
            terminos.add(sin_tildes((reac.get("reaccion") or "").strip().lower()))
            sistema[reac.get("sistema_fuente")] += peso
            frecuencia[reac.get("frecuencia_fuente")] += peso
    terminos.discard("")
    n, arboles = len(mapa), len(ficheros)
    print("\n3. EXTRACCIÓN CON LLAMA 3.3 70B")
    print(f"   medicamentos                                  {n:>7,}")
    print(f"   árboles distintos                             {arboles:>7,}")
    print(f"     con salida truncada                         {truncados:>7,}  ({pct(truncados, arboles)})")
    print(f"     con salida vacía                            {vacios:>7,}  ({pct(vacios, arboles)})")
    print(f"   declaraciones de RAM                          {declaraciones:>7,}  ({declaraciones / n:.1f} por medicamento)")
    print(f"   términos de RAM distintos                     {len(terminos):>7,}")
    print("   origen del SOC:        " + ", ".join(f"{k} {pct(v, declaraciones)}" for k, v in sistema.most_common()))
    print("   origen de la frecuencia: " + ", ".join(f"{k} {pct(v, declaraciones)}" for k, v in frecuencia.most_common()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--datos", help="carpeta de datos (por defecto FARMATOX_OUTPUTS o salidas_pipeline/)")
    datos = carpeta_de_datos(ap.parse_args().datos)
    faltan = [p for p in ("resultado_medicamento_preprocesado_parquet", "secciones_con_consenso_OK.json",
                          "salida_70b/mapa_nregistro_hash.json") if not (datos / p).exists()]
    if faltan:
        sys.exit(f"Faltan en {datos}: {', '.join(faltan)}. Descárgalos con: python descargar_datos.py")
    snapshot(datos)
    andamiaje(datos)
    extraccion_70b(datos)


if __name__ == "__main__":
    main()
