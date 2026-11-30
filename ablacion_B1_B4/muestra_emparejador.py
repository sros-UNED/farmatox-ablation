"""Construye una muestra ciega para validar a mano el emparejador.

Aceptados: pares que el emparejador unió con score entre el umbral y 1,0
(los de score 1 son idénticos y no hay nada que juzgar).
Rechazados: para cada reacción anotada que quedó sin emparejar, el candidato
más parecido entre las predicciones sobrantes del mismo fármaco, con su score.

Salida:
  muestra_emparejador.xlsx  -> lo que se revisa. Sin score y sin la decisión.
  clave_muestra.csv         -> la clave. No abrir hasta terminar.
"""
import json, random, unicodedata, sys
from pathlib import Path
import numpy as np, pandas as pd

LIBRO = sys.argv[1] if len(sys.argv) > 1 else "evaluaciones/gpt-4o__C__semantico.xlsx"
N_POR_GRUPO, UMBRAL, SEMILLA = 300, 0.72, 20260406

cache = json.load(open("embeddings_cache_openai.json"))
if isinstance(cache, dict) and "textos" in cache:
    cache = dict(zip(cache["textos"], cache["vectores"]))

def norma(t):
    t = unicodedata.normalize("NFKD", str(t).lower().strip())
    return "".join(c for c in t if not unicodedata.combining(c))

_idx = {norma(k): np.asarray(v, dtype=np.float32) for k, v in cache.items()}

def vec(t):
    v = _idx.get(norma(t))
    return None if v is None else v / (np.linalg.norm(v) + 1e-9)

xl = pd.ExcelFile(LIBRO)
aceptados, rechazados, sin_vector = [], [], 0

for hoja in xl.sheet_names:
    if hoja == "RESUMEN":
        continue
    d = xl.parse(hoja, header=None)
    cab = str(d.iloc[0, 0])
    farmaco = cab.split(" (ID:")[0]
    filas = d[d[0].isin(["TP", "FN", "FP"])]

    for _, f in filas[filas[0] == "TP"].iterrows():
        s = float(f[3])
        if UMBRAL <= s < 1.0:
            aceptados.append((farmaco, f[1], f[2], s))

    fns = [f[1] for _, f in filas[filas[0] == "FN"].iterrows()]
    fps = [f[2] for _, f in filas[filas[0] == "FP"].iterrows()]
    vfps = [(p, vec(p)) for p in fps]
    vfps = [(p, v) for p, v in vfps if v is not None]
    for gt in fns:
        vg = vec(gt)
        if vg is None or not vfps:
            sin_vector += 1
            continue
        p, s = max(((p, float(vg @ v)) for p, v in vfps), key=lambda x: x[1])
        rechazados.append((farmaco, gt, p, s))

rnd = random.Random(SEMILLA)
acep = rnd.sample(aceptados, min(N_POR_GRUPO, len(aceptados)))
rech = rnd.sample(rechazados, min(N_POR_GRUPO, len(rechazados)))
filas = [(*r, "aceptado") for r in acep] + [(*r, "rechazado") for r in rech]
rnd.shuffle(filas)

clave = pd.DataFrame(filas, columns=["farmaco", "anotado", "extraido", "score", "decision"])
clave.insert(0, "id", range(1, len(clave) + 1))
clave.to_csv("clave_muestra.csv", index=False)

rev = clave[["id", "farmaco", "anotado", "extraido"]].copy()
rev.columns = ["id", "fármaco", "término anotado", "término extraído"]
rev["¿misma reacción? (s/n/d)"] = ""
rev["comentario"] = ""
with pd.ExcelWriter("muestra_emparejador.xlsx", engine="openpyxl") as w:
    rev.to_excel(w, sheet_name="revision", index=False)
    h = w.sheets["revision"]
    for col, anch in zip("ABCDEF", (5, 34, 40, 40, 24, 30)):
        h.column_dimensions[col].width = anch
    h.freeze_panes = "A2"

print(f"aceptados disponibles: {len(aceptados)} | rechazados: {len(rechazados)}"
      f" | sin vector en caché: {sin_vector}")
print(f"muestra: {len(acep)} + {len(rech)} = {len(filas)} filas")
