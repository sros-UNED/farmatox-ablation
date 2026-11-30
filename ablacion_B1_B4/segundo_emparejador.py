#!/usr/bin/env python
"""
Segunda mitad de B5: ¿depende el resultado del modelo de embeddings?

Qué se pretende
---------------
El barrido de umbrales (curva_umbral.py) demostró que la conclusión no depende
del corte. Queda la otra elección arbitraria: el modelo que produce los
vectores. Aquí se reevalúan las catorce celdas base con un emparejador
deliberadamente distinto del publicado y se comprueba que **el signo de la
ganancia del árbol no cambia**.

Por qué SapBERT multilingüe
---------------------------
El emparejador publicado, text-embedding-3-small, es de propósito general,
entrenado con texto web y centrado en inglés. SapBERT-UMLS-all-lang es su
opuesto en los tres ejes: dominio biomédico, entrenado con sinónimos de UMLS y
multilingüe de verdad. Que dos modelos generalistas coincidan no demostraría
nada; que coincidan estos dos, sí.

Lo que esta prueba NO demuestra
-------------------------------
Que el emparejador acierte. Dos modelos de embeddings pueden equivocarse en la
misma dirección: ambos aceptan "anemia hemolítica" contra "anemia", que son
reacciones distintas en farmacovigilancia. Eso solo lo detecta la revisión
manual (muestra_emparejador.py). Esta prueba mide estabilidad, no validez, y
en el artículo hay que decirlo con esas palabras.

Uso
---
    python segundo_emparejador.py                 # SapBERT, las 14 celdas
    python segundo_emparejador.py --modelo FremyCompany/BioLORD-2023-M
    python segundo_emparejador.py --solo-tabla    # rehace la tabla con lo evaluado

Requisito
---------
    pip install sentence-transformers
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

CAMPO = "sistema_dado_reaccion"   # la atribución, que es donde vive la tesis

# Para cada extractor, cuál es su condición "sin estructurar". El diccionario
# no procesa HTML, así que su punto de partida es B y no A.
PARTIDA = {"lexico-inducido": "B"}


def celdas_base() -> list[str]:
    return [p.stem for p in sorted(config.DIR_PRED.glob("*.json"))
            if not p.name.endswith(".telemetria.json")
            and "__retry" not in p.stem and "__fb" not in p.stem]


def sufijo(modelo: str) -> str:
    return "__" + modelo.split("/")[-1].replace("_", "-")


def evaluar(celda: str, modelo: str) -> Path:
    destino = config.DIR_EVAL / f"{celda}__semantico{sufijo(modelo)}.json"
    if destino.exists():
        return destino
    entorno = dict(os.environ, MATCHER_BACKEND="local", MATCHER_MODELO=modelo)
    subprocess.run([sys.executable, "evaluar_celda.py", "--celda", celda,
                    "--modelo", modelo], check=True, env=entorno)
    return destino


def leer(ruta: Path) -> float | None:
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    v = (d.get("metricas_globales", {}).get("condicional", {})
          .get(CAMPO, {}).get("macro_precision_condicional"))
    return None if v is None else float(v) * 100


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=config.MATCHER_MODELO_ALT)
    p.add_argument("--solo-tabla", action="store_true")
    a = p.parse_args()

    celdas = celdas_base()
    print(f"{len(celdas)} celdas | emparejador: {a.modelo}")
    print("La caché de este modelo se crea la primera vez; son <2.000 términos.\n")

    for i, c in enumerate(celdas, 1):
        destino = config.DIR_EVAL / f"{c}__semantico{sufijo(a.modelo)}.json"
        if a.solo_tabla and not destino.exists():
            continue
        if not a.solo_tabla:
            print(f"[{i}/{len(celdas)}] {c}")
            evaluar(c, a.modelo)

    # Tabla comparativa: ganancia del árbol con cada emparejador.
    filas = []
    for extractor in sorted({c.split("__")[0] for c in celdas}):
        ini = PARTIDA.get(extractor, "A")
        fila = {"extractor": extractor, "partida": ini}
        for etiqueta, suf in (("publicado", ""), ("alternativo", sufijo(a.modelo))):
            vals = {}
            for cond in (ini, "C"):
                r = config.DIR_EVAL / f"{extractor}__{cond}__semantico{suf}.json"
                vals[cond] = leer(r) if r.exists() else None
            fila[etiqueta] = (None if None in vals.values()
                              else round(vals["C"] - vals[ini], 1))
        filas.append(fila)

    ancho = max(len(f["extractor"]) for f in filas)
    print(f"\nGanancia del árbol en {CAMPO} (puntos)\n")
    print(f"{'extractor':<{ancho}}  {'publicado':>10}  {'alternativo':>12}  signo")
    constante, comparables = True, 0
    for f in filas:
        a_, b_ = f["publicado"], f["alternativo"]
        col_a = f"{a_:>+10.1f}" if a_ is not None else f"{'—':>10}"
        col_b = f"{b_:>+12.1f}" if b_ is not None else f"{'—':>12}"
        if a_ is None or b_ is None:
            print(f"{f['extractor']:<{ancho}}  {col_a}  {col_b}  (sin evaluar)")
            continue
        igual = (a_ > 0) == (b_ > 0)
        constante &= igual
        comparables += 1
        print(f"{f['extractor']:<{ancho}}  {col_a}  {col_b}  "
              f"{'constante' if igual else 'CAMBIA'}")

    if not comparables:
        print("\nNada que comparar todavía: ninguna celda evaluada con "
              f"{a.modelo}. Ejecuta sin --solo-tabla.")
    else:
        print("\n" + (f"El signo se mantiene con los dos emparejadores "
                      f"({comparables}/{len(filas)} extractores)."
                      if constante else
                      "ATENCIÓN: el signo cambia. Mirar qué celda y por qué."))

    salida = config.DIR_MATRIZ / f"segundo_emparejador{sufijo(a.modelo)}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    with open(salida, "w", encoding="utf-8") as f:
        f.write("extractor,partida,ganancia_publicado,ganancia_alternativo\n")
        for r in filas:
            f.write(f"{r['extractor']},{r['partida']},"
                    f"{r['publicado']},{r['alternativo']}\n")
    print(f"-> {salida}")


if __name__ == "__main__":
    main()
