#!/usr/bin/env python3
"""
Exporta a CSV las tripletas del grafo de FarmaTox cargado en Neo4j
(un volcado de la base de datos del grafo desplegado, cargado en un Neo4j local).

Cómo guarda el grafo cada registro:
  (Reaccion_adversa)-[REACCION_ADVERSA_DE]->(Frecuencia)-[FRECUENCIA_DE]->(Trastorno)
      -[TRASTORNO_DE]->(Principio_activo)-[PRINCIPIO_ACTIVO_DE]->(Medicamento)

Los nodos Frecuencia, Trastorno y Principio_activo están compartidos por todos los
medicamentos, así que un registro NO se puede seguir por la cadena de nodos. Se sigue
por los UUID que lleva cada relación REACCION_ADVERSA_DE:
  r.frecuencia -> uuid de su relación FRECUENCIA_DE        (da el trastorno)
  r.trastorno  -> uuid de su relación TRASTORNO_DE         (da el principio activo)
  r.p_activo   -> uuid de su relación PRINCIPIO_ACTIVO_DE  (da el medicamento)

El script saca las cuatro tablas de relaciones, las une por UUID y comprueba en
TODOS los registros que la cadena encaja (columna cadena_ok).

Uso:
  pip install neo4j pandas
  python exportar_tripletas_neo4j.py                 # -> ./tripletas_farmatox.csv
  python exportar_tripletas_neo4j.py otra_ruta.csv

Requiere un Neo4j 5 con el grafo cargado en bolt://localhost:7687, sin contraseña.
Solo lee del grafo: no modifica nada.
"""
import sys
import time
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

URI = "bolt://localhost:7687"
SALIDA = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("tripletas_farmatox.csv")
)

CONSULTAS = {
    "REACCION_ADVERSA_DE": """
        MATCH (ra:Reaccion_adversa)-[r:REACCION_ADVERSA_DE]->(f:Frecuencia)
        RETURN r.uuid AS uuid, r.nregistro AS nregistro, ra.nombre AS reaccion,
               f.nombre AS frecuencia, r.frecuencia AS ref_frecuencia,
               r.trastorno AS ref_trastorno, r.p_activo AS ref_p_activo
    """,
    "FRECUENCIA_DE": """
        MATCH (f:Frecuencia)-[x:FRECUENCIA_DE]->(t:Trastorno)
        RETURN x.uuid AS uuid, f.nombre AS frecuencia_origen, t.nombre AS trastorno
    """,
    "TRASTORNO_DE": """
        MATCH (t:Trastorno)-[x:TRASTORNO_DE]->(pa:Principio_activo)
        RETURN x.uuid AS uuid, t.nombre AS trastorno_origen,
               pa.nombre AS principio_activo
    """,
    "PRINCIPIO_ACTIVO_DE": """
        MATCH (pa:Principio_activo)-[x:PRINCIPIO_ACTIVO_DE]->(m:Medicamento)
        RETURN x.uuid AS uuid, pa.nombre AS principio_activo_origen,
               m.nombre AS medicamento, m.nregistro AS nregistro_medicamento
    """,
}


def como_texto(valor):
    """Algunos nodos Frecuencia guardan el nombre como lista: se unen con ' | '."""
    if isinstance(valor, list):
        return " | ".join(str(v) for v in valor)
    return valor


def leer(driver, tipo, consulta):
    """Lee una tabla de relaciones del grafo, en streaming, columna a columna."""
    t0 = time.time()
    columnas = None
    n = 0
    with driver.session(database="neo4j") as sesion:
        for registro in sesion.run(consulta):
            if columnas is None:
                columnas = {k: [] for k in registro.keys()}
            for k, v in registro.items():
                columnas[k].append(como_texto(v))
            n += 1
            if n % 250_000 == 0:
                print(f"  {tipo}: {n:,} filas...", flush=True)
    df = pd.DataFrame(columnas or {})
    print(f"{tipo}: {len(df):,} filas leídas en {time.time() - t0:.0f} s", flush=True)
    return df


def sin_repetidos(df, tipo):
    """Avisa si un uuid aparece más de una vez (multiplicaría filas al unir)."""
    rep = int(df["uuid"].duplicated().sum())
    if rep:
        print(f"AVISO: {rep:,} uuid repetidos en {tipo}; se usa la primera aparición")
    return df.drop_duplicates("uuid")


def main():
    with GraphDatabase.driver(URI, auth=None) as driver:
        driver.verify_connectivity()
        tablas = {tipo: leer(driver, tipo, q) for tipo, q in CONSULTAS.items()}

    ra = tablas["REACCION_ADVERSA_DE"]
    fr = sin_repetidos(tablas["FRECUENCIA_DE"], "FRECUENCIA_DE")
    tr = sin_repetidos(tablas["TRASTORNO_DE"], "TRASTORNO_DE")
    pa = sin_repetidos(tablas["PRINCIPIO_ACTIVO_DE"], "PRINCIPIO_ACTIVO_DE")

    df = (
        ra.merge(fr.rename(columns={"uuid": "ref_frecuencia"}), on="ref_frecuencia", how="left")
        .merge(tr.rename(columns={"uuid": "ref_trastorno"}), on="ref_trastorno", how="left")
        .merge(pa.rename(columns={"uuid": "ref_p_activo"}), on="ref_p_activo", how="left")
    )

    # Comprobaciones de la cadena, registro a registro
    sin_trastorno = df["trastorno"].isna()
    sin_pactivo = df["principio_activo"].isna()
    sin_medicamento = df["medicamento"].isna()
    frec_distinta = ~sin_trastorno & (df["frecuencia"] != df["frecuencia_origen"])
    trast_distinto = ~sin_pactivo & (df["trastorno"] != df["trastorno_origen"])
    pa_distinto = ~sin_medicamento & (df["principio_activo"] != df["principio_activo_origen"])
    nreg_distinto = ~sin_medicamento & (df["nregistro"] != df["nregistro_medicamento"])

    df["cadena_ok"] = ~(
        sin_trastorno | sin_pactivo | sin_medicamento
        | frec_distinta | trast_distinto | pa_distinto | nreg_distinto
    )

    print("\nComprobación de la cadena (número de registros):")
    print(f"  uuid de frecuencia sin resolver:          {int(sin_trastorno.sum()):,}")
    print(f"  uuid de trastorno sin resolver:           {int(sin_pactivo.sum()):,}")
    print(f"  uuid de principio activo sin resolver:    {int(sin_medicamento.sum()):,}")
    print(f"  frecuencia que no encaja con su enlace:   {int(frec_distinta.sum()):,}")
    print(f"  trastorno que no encaja con su enlace:    {int(trast_distinto.sum()):,}")
    print(f"  principio activo que no encaja:           {int(pa_distinto.sum()):,}")
    print(f"  nregistro distinto del del medicamento:   {int(nreg_distinto.sum()):,}")
    print(f"  REGISTROS CON LA CADENA COMPLETA Y COHERENTE: "
          f"{int(df['cadena_ok'].sum()):,} de {len(df):,}")

    salida = df[
        ["nregistro", "medicamento", "principio_activo", "trastorno",
         "frecuencia", "reaccion", "cadena_ok", "uuid"]
    ].sort_values(["nregistro", "principio_activo", "trastorno", "frecuencia", "reaccion"])

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    salida.to_csv(SALIDA, index=False, encoding="utf-8")

    print("\nResumen del CSV:")
    print(f"  filas (tripletas):         {len(salida):,}")
    print(f"  medicamentos (nregistro):  {salida['nregistro'].nunique():,}")
    print(f"  principios activos:        {salida['principio_activo'].nunique():,}")
    print(f"  trastornos:                {salida['trastorno'].nunique():,}")
    print(f"  frecuencias:               {salida['frecuencia'].nunique():,}")
    print(f"  reacciones:                {salida['reaccion'].nunique():,}")
    print(f"\nEscrito en {SALIDA}")


if __name__ == "__main__":
    main()
