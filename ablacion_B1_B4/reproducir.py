#!/usr/bin/env python
"""
reproducir.py — regenera, con una sola orden, las tablas del artículo.

    python reproducir.py

Parte de las evaluaciones guardadas en evaluaciones/ (no llama a ningún modelo
ni a ninguna API, así que no necesita clave ni GPU) y escribe en
articulo/tablas85/ los seis ficheros que el manuscrito incluye con \\input{}:

    matriz_semantico.tex        F1 por campo, extractor y representación
    significancia_completa.tex  contrastes pareados de la F1 de tripleta
    significancia_detec.tex     contrastes pareados de la atribución de SOC y frecuencia
    robustez_triplete.tex       ganancia de la tripleta en cada umbral (0,70–0,95)
    descomposicion_macro.tex    detección frente a atribución
    adjudicacion.tex            adjudicación ciega del emparejador

Pasos:
  1. agregar_matriz.py en los seis umbrales (matriz/matriz_ablacion_uXX.csv);
  2. curva_umbral.py (matriz/curva_umbral.csv);
  3. articulo/generar_tablas.py al umbral del artículo (0,85), del que se toman
     solo las tablas anteriores. La tabla completa de significancia trae los
     tres criterios; el manuscrito la publica partida en dos ficheros: la F1 de
     tripleta en significancia_completa.tex y los dos condicionales en
     significancia_detec.tex.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
UMBRAL = "0.85"
UMBRALES = ["0.70", "0.75", "0.80", "0.85", "0.90", "0.95"]


def ejecutar(*args: str) -> None:
    print("$ python", " ".join(args))
    subprocess.run([sys.executable, *args], cwd=AQUI, check=True,
                   stdout=subprocess.DEVNULL)


def cargar_generador():
    # generar_tablas.py lee el umbral de publicación del entorno al importarse.
    os.environ.update(FT_MODO=f"u{UMBRAL}", FT_SUF="85", FT_UMBRAL=UMBRAL)
    ruta = AQUI / "articulo" / "generar_tablas.py"
    spec = importlib.util.spec_from_file_location("generar_tablas", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def partir_significancia(tabla: str) -> tuple[str, str]:
    """Separa la tabla de tres criterios en (tripleta, condicionales)."""
    lineas = tabla.splitlines()
    cabecera = lineas[:lineas.index(r"\midrule") + 1]
    pie = [r"\bottomrule", r"\end{tabular}"]
    cuerpo = lineas[len(cabecera):-len(pie)]
    corte = cuerpo.index(r"\addlinespace")
    tripleta = cuerpo[:corte]
    condicionales = cuerpo[corte + 1:]
    return ("\n".join(cabecera + tripleta + pie),
            "\n".join(cabecera + condicionales + pie))


def main() -> None:
    for u in UMBRALES:
        ejecutar("agregar_matriz.py", "--modo", f"u{u}", "--sin-figura")
    ejecutar("curva_umbral.py")

    gt = cargar_generador()
    gt.regenerar_condicionales()
    triple, condicionales = partir_significancia(gt.tabla_significancia_completa())
    tablas = {
        "matriz_semantico": gt.tabla_matriz(gt.MODO),
        "significancia_completa": triple,
        "significancia_detec": condicionales,
        "robustez_triplete": gt.tabla_robustez_triplete(),
        "descomposicion_macro": gt.tabla_descomposicion_macro(),
        "adjudicacion": gt.tabla_adjudicacion(),
    }
    for nombre, cuerpo in tablas.items():
        destino = gt.SALIDA / f"{nombre}.tex"
        destino.write_text(cuerpo + "\n", encoding="utf-8")
        print(f"-> {destino.relative_to(AQUI)}")


if __name__ == "__main__":
    main()
