#!/usr/bin/env python
"""
Barrido del umbral del emparejador: ¿cambia el ORDEN entre condiciones?

Qué se pretende
---------------
Todos los números de la matriz dependen de un umbral de similitud (0,72) que el
manuscrito no justifica. La objeción previsible de un revisor no es que 0,72
esté mal —no hay un valor óptimo— sino que los resultados cuelgan de una
elección arbitraria. Lo que hay que demostrar es que **el orden entre
condiciones es invariante al umbral**: que C siga por encima de A en el modelo
pequeño, y que las cuatro sigan empatadas en los grandes, se mueva donde se
mueva el corte.

Por qué es barato
-----------------
El evaluador cachea los embeddings en disco, y la caché ya está caliente de las
dieciocho celdas evaluadas. Cambiar el umbral no requiere volver a llamar a la
API: solo redecide comparaciones sobre vectores ya calculados.

Uso
---
    python curva_umbral.py                       # barrido completo y figura
    python curva_umbral.py --umbrales 0.70 0.80  # subconjunto
    python curva_umbral.py --solo-figura         # rehace la figura con lo ya evaluado
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

UMBRALES = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
CAMPO = "sistema_dado_reaccion"   # la atribución, que es donde vive la tesis


def celdas_base() -> list[str]:
    """Las celdas de la matriz principal, sin variantes __retry ni __fb."""
    vistas = []
    for p in sorted(config.DIR_PRED.glob("*.json")):
        if p.name.endswith(".telemetria.json"):
            continue
        if "__retry" in p.stem or "__fb" in p.stem:
            continue
        vistas.append(p.stem)
    return vistas


def evaluar(celda: str, umbral: float) -> Path:
    destino = config.DIR_EVAL / f"{celda}__u{umbral:.2f}.json"
    if destino.exists():
        return destino
    subprocess.run([sys.executable, "evaluar_celda.py", "--celda", celda,
                    "--umbral", str(umbral)], check=True)
    return destino


def recoger(umbrales: list[float]) -> "pd.DataFrame":
    import pandas as pd
    filas = []
    for celda in celdas_base():
        ext, cond = celda.split("__")[0], celda.split("__")[1]
        for u in umbrales:
            f = config.DIR_EVAL / f"{celda}__u{u:.2f}.json"
            if not f.exists():
                continue
            m = json.load(open(f, encoding="utf-8"))["metricas_globales"]
            filas.append(dict(
                extractor=ext, condicion=cond, umbral=u,
                condicional=m["condicional"][CAMPO]["macro_precision_condicional"] * 100,
                f1_adr=m["macro"]["reaccion"]["F1"] * 100,
                f1_triplete=m["macro"]["reaccion+sistema+frecuencia"]["F1"] * 100,
            ))
    return pd.DataFrame(filas)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--umbrales", type=float, nargs="+", default=UMBRALES)
    p.add_argument("--solo-figura", action="store_true")
    a = p.parse_args()

    celdas = celdas_base()
    if not a.solo_figura:
        total = len(celdas) * len(a.umbrales)
        print(f"{len(celdas)} celdas × {len(a.umbrales)} umbrales = {total} evaluaciones.")
        print("La caché de embeddings está caliente, así que no hay coste de API.\n")
        for i, celda in enumerate(celdas, 1):
            for u in a.umbrales:
                print(f"[{i}/{len(celdas)}] {celda} @ {u:.2f}", flush=True)
                evaluar(celda, u)

    df = recoger(a.umbrales)
    if df.empty:
        raise SystemExit("No hay evaluaciones que recoger.")
    salida = config.DIR_MATRIZ / "curva_umbral.csv"
    df.to_csv(salida, index=False)
    print(f"\n  -> {salida}")

    print("\n=== ¿se mantiene el orden entre condiciones? ===")
    for ext in df.extractor.unique():
        s = df[df.extractor == ext]
        piv = s.pivot_table(index="umbral", columns="condicion", values="condicional")
        conds = [c for c in ("A", "B", "Cp", "C") if c in piv.columns]
        if len(conds) < 2:
            continue
        ordenes = {tuple(piv.loc[u, conds].sort_values().index) for u in piv.index}
        print(f"  {ext:18s} {'INVARIANTE' if len(ordenes) == 1 else 'CAMBIA'} "
              f"({len(ordenes)} orden(es) distintos en {len(piv)} umbrales)")
        print(piv[conds].round(1).to_string().replace("\n", "\n    "))


if __name__ == "__main__":
    main()
