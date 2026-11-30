#!/usr/bin/env python3
"""Deriva matriz/robustez_umbral.csv desde matriz/curva_umbral.csv.

Hasta ahora robustez_umbral.csv no lo escribia ningun guion: estaba hecho a
mano, con etiquetas de publicacion distintas de los alias internos, y por eso
un extractor nuevo no podia entrar en tab:robustez. Esto lo genera.

La ganancia es la precision condicional del SOC en C menos la de la entrada
sin estructurar: A para los modelos de lenguaje, B para el diccionario, que no
parsea HTML y no tiene condicion A.

Verificado: reproduce los 24 valores del fichero del 6-oct-2026 exactamente.
"""
from pathlib import Path
import pandas as pd

AQUI = Path(__file__).resolve().parent
MATRIZ = AQUI / "matriz"

# Etiquetas de publicacion. Las cuatro primeras son las que ya estan citadas en
# el articulo y no se tocan; Mistral Nemo 12B es la que faltaba.
ETIQUETAS = {
    "lexico-inducido":   "diccionario",
    "llama-3.1-8b":      "Llama 3.1 8B",
    "mistral-nemo-12b":  "Mistral Nemo 12B",
    "llama-3.3-70b-fp8": "Llama 3.3 70B",
    "gpt-4o":            "gpt-4o",
}


def main() -> None:
    cu = pd.read_csv(MATRIZ / "curva_umbral.csv")
    umbrales = sorted(cu.umbral.unique())
    filas = []
    for ext, eti in ETIQUETAS.items():
        s = cu[cu.extractor == ext]
        if s.empty:
            print(f"  (sin datos de barrido: {ext})")
            continue
        base = "B" if ext.startswith("lexico") else "A"
        fila, ganancias = {"extractor": eti}, []
        for u in umbrales:
            c = s[(s.condicion == "C") & (s.umbral == u)]["condicional"]
            a = s[(s.condicion == base) & (s.umbral == u)]["condicional"]
            if c.empty or a.empty:
                fila[str(u)] = float("nan"); continue
            g = round(float(c.iloc[0]) - float(a.iloc[0]), 2)
            fila[str(u)] = g
            ganancias.append(g)
        fila["signo constante"] = bool(ganancias) and (
            all(g > 0 for g in ganancias) or all(g < 0 for g in ganancias))
        filas.append(fila)

    destino = MATRIZ / "robustez_umbral.csv"
    df = pd.DataFrame(filas)
    df.to_csv(destino, index=False)
    print(f"-> {destino.relative_to(AQUI)}  ({len(df)} extractores, {len(umbrales)} umbrales)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
