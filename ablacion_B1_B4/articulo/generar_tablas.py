#!/usr/bin/env python
"""
Genera las tablas del manuscrito desde los CSV de la matriz.

Ningún número del artículo se teclea a mano: este guion es la única fuente.
Si se reejecuta un experimento, se vuelve a lanzar esto y las tablas cambian
solas. Salida en articulo/tablas<SUF>/*.tex (tablas85/ al umbral 0,85), que el
manuscrito incluye con \\input{}. La orden que regenera las tablas del artículo
es ../reproducir.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import json

import pandas as pd

import os

# Punto de operacion del emparejador. Por defecto el historico (0,72); con
#   FT_MODO=u0.85 FT_SUF=85 FT_UMBRAL=0.85
# el mismo guion lee las evaluaciones a 0,85 y escribe en los directorios 85.
MODO   = os.getenv("FT_MODO", "semantico")
SUF    = os.getenv("FT_SUF", "")
UMBRAL_PUB = float(os.getenv("FT_UMBRAL", "0.72"))

AQUI = Path(__file__).resolve().parent
MATRIZ = AQUI.parent / "matriz"
EVALUACIONES = AQUI.parent / "evaluaciones"
SALIDA = AQUI / f"tablas{SUF}"
SALIDA.mkdir(exist_ok=True)

# Orden y nombres de publicación. El orden es por capacidad creciente, que es
# el eje del artículo; el diccionario abre como suelo sin red neuronal.
EXTRACTORES = [
    ("lexico-inducido",   r"Dictionary"),
    ("llama-3.1-8b",      r"Llama 3.1 8B"),
    ("mistral-nemo-12b",  r"Mistral Nemo 12B"),
    ("llama-3.3-70b-fp8", r"Llama 3.3 70B"),
    ("gpt-4o",            r"GPT-4o"),
]
# El artículo presenta tres condiciones. La variante del árbol sin
# canonicalización RxNorm (Cp) es un resultado nulo declarado y vive en el
# apéndice: no cambia ningún campo más de 1,8 puntos ni la métrica principal
# más de 0,3, así que una columna en cada tabla solo sería ruido.
CONDICIONES = [("A", "A"), ("B", "B"), ("C", "C")]
CONDICIONES_APENDICE = [("Cp", r"C$'$"), ("C", "C")]
CAMPOS = [("ADR", "ADR"), ("SOC", "SOC"), ("Frecuencia", "Frequency"),
          ("ADR+SOC+Frec.", "Triplet")]


def _f(x, dec=1, signo=False):
    """Formatea un número para LaTeX. El guion ASCII se compone como guion,
    no como signo menos, así que los negativos van en modo matemático."""
    if pd.isna(x):
        return "--"
    t = f"{x:+.{dec}f}" if signo else f"{x:.{dec}f}"
    return t.replace("-", "$-$")


def regenerar_condicionales() -> None:
    """
    Reconstruye matriz/condicionales_por_celda.csv desde las evaluaciones.

    Este fichero se había creado a mano en una sesión anterior y por eso no
    incluía los extractores añadidos después. Generarlo aquí lo pone en la
    misma cadena que el resto: si aparece una celda nueva, basta reejecutar.
    """
    filas = []
    for ruta in sorted(EVALUACIONES.glob(f"*__{MODO}.json")):
        tallo = ruta.stem[: -len(f"__{MODO}")]
        if "__retry" in tallo or "__fb" in tallo or "__u0." in tallo:
            continue
        if tallo.count("__") != 1:          # variantes con sufijo de emparejador
            continue
        extractor, condicion = tallo.split("__")
        cond = json.loads(ruta.read_text(encoding="utf-8"))
        cond = cond.get("metricas_globales", {}).get("condicional", {})
        for campo, v in cond.items():
            filas.append({"extractor": extractor, "condicion": condicion,
                          "campo": campo,
                          "macro": round(v["macro_precision_condicional"] * 100, 1),
                          "n": v.get("n_matcheadas")})
    df = pd.DataFrame(filas)
    destino = MATRIZ / f"condicionales_por_celda{SUF}.csv"
    df.to_csv(destino, index=False)
    print(f"-> {destino.relative_to(AQUI.parent)}  ({len(df)} filas, "
          f"{df.extractor.nunique()} extractores)")


def tabla_matriz(modo: str) -> str:
    """Matriz principal: F1 macro por extractor x condicion x campo."""
    d = pd.read_csv(MATRIZ / f"matriz_ablacion_{modo}.csv")
    d = d[d.estrategia == "auto"]
    piv = d.pivot_table(index=["extractor", "campo"], columns="condicion",
                        values="macro_f1")
    filas = []
    for ext, eti in EXTRACTORES:
        filas.append(rf"\multicolumn{{{len(CONDICIONES)+1}}}{{@{{}}l}}{{\textit{{{eti}}}}}\\")
        for campo, cam_eti in CAMPOS:
            if (ext, campo) not in piv.index:
                continue
            r = piv.loc[(ext, campo)]
            celdas = " & ".join(
                _f(r[c] * 100) if c in r.index and pd.notna(r[c]) else "--"
                for c, _ in CONDICIONES)
            filas.append(rf"\quad {cam_eti} & {celdas}\\")
        filas.append(r"\addlinespace")
    cab = " & ".join(e for _, e in CONDICIONES)
    return "\n".join([
        rf"\begin{{tabular}}{{@{{}}l{'r' * len(CONDICIONES)}@{{}}}}",
        r"\toprule",
        rf"Field & {cab}\\", r"\midrule", *filas[:-1],
        r"\bottomrule", r"\end{tabular}"])


def tabla_condicional() -> str:
    """El resultado principal: precision condicional del SOC dada la ADR."""
    d = pd.read_csv(MATRIZ / f"condicionales_por_celda{SUF}.csv")
    d = d[d.campo == "sistema_dado_reaccion"]
    piv = d.pivot_table(index="extractor", columns="condicion", values="macro")
    filas = []
    for ext, eti in EXTRACTORES:
        if ext not in piv.index:
            continue
        r = piv.loc[ext]
        ini = "B" if ext == "lexico-inducido" else "A"
        delta = (r["C"] - r[ini]) if pd.notna(r.get("C")) and pd.notna(r.get(ini)) else None
        celdas = " & ".join(_f(r[c]) if c in r.index and pd.notna(r[c]) else "--"
                            for c, _ in CONDICIONES)
        d_txt = "--" if delta is None else _f(delta, signo=True)
        filas.append(rf"{eti} & {celdas} & \textbf{{{d_txt}}}\\")
    cab = " & ".join(e for _, e in CONDICIONES)
    return "\n".join([
        rf"\begin{{tabular}}{{@{{}}l{'r' * (len(CONDICIONES) + 1)}@{{}}}}",
        r"\toprule",
        rf"Extractor & {cab} & $\Delta$\\", r"\midrule", *filas,
        r"\bottomrule", r"\end{tabular}"])


def tabla_robustez() -> str:
    """Las dos pruebas de robustez del emparejador en una sola tabla."""
    u = pd.read_csv(MATRIZ / "robustez_umbral.csv")
    s = pd.read_csv(MATRIZ /
                    "segundo_emparejador__SapBERT-UMLS-2020AB-all-lang-from-XLMR.csv")
    cols_u = [c for c in u.columns
              if c.replace(".", "").replace("-", "").isdigit()]
    # robustez_umbral.csv usa las etiquetas de publicación en castellano de la
    # figura; el CSV del segundo emparejador usa los alias internos. Se puentean
    # aquí en vez de renombrar ninguno de los dos, que ya están citados.
    EN_CURVA = {"lexico-inducido": "diccionario", "llama-3.1-8b": "Llama 3.1 8B",
                "mistral-nemo-12b": "Mistral Nemo 12B",
                "llama-3.3-70b-fp8": "Llama 3.3 70B", "gpt-4o": "gpt-4o"}
    filas = []
    for ext, eti in EXTRACTORES:
        if ext not in EN_CURVA:        # extractor posterior al barrido
            filas.append(rf"{eti} & " + " & ".join(["--"] * (len(cols_u) + 1))
                         + r"\\")
            continue
        fu = u[u.extractor == EN_CURVA[ext]]
        vals = ([_f(float(fu.iloc[0][c])) for c in cols_u] if len(fu) else
                ["--"] * len(cols_u))
        fs = s[s.extractor == ext]
        alt = _f(float(fs.iloc[0]["ganancia_alternativo"])) if len(fs) else "--"
        filas.append(rf"{eti} & " + " & ".join(vals) + rf" & {alt}\\")
    cab = " & ".join(f"{float(c):.2f}" for c in cols_u)
    n = len(cols_u)
    return "\n".join([
        rf"\begin{{tabular}}{{@{{}}l{'r' * n}|r@{{}}}}", r"\toprule",
        rf"& \multicolumn{{{n}}}{{c|}}{{Threshold (published matcher)}} & SapBERT\\",
        rf"Extractor & {cab} & (0.72)\\", r"\midrule", *filas,
        r"\bottomrule", r"\end{tabular}"])


def tabla_consenso() -> str:
    """Apéndice: C' frente a C, es decir qué aporta la canonicalización RxNorm."""
    d = pd.read_csv(MATRIZ / f"matriz_ablacion_{MODO}.csv")
    d = d[d.estrategia == "auto"]
    piv = d.pivot_table(index=["extractor", "campo"], columns="condicion",
                        values="macro_f1")
    filas = []
    for ext, eti in EXTRACTORES:
        if (ext, "ADR") not in piv.index or pd.isna(piv.loc[(ext, "ADR"), "Cp"]):
            continue
        filas.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{eti}}}}}\\")
        for campo, cam_eti in CAMPOS:
            if (ext, campo) not in piv.index:
                continue
            r = piv.loc[(ext, campo)]
            dif = (r["C"] - r["Cp"]) * 100
            filas.append(rf"\quad {cam_eti} & {_f(r['Cp'] * 100)} & "
                         rf"{_f(r['C'] * 100)} & {_f(dif, signo=True)}\\")
        filas.append(r"\addlinespace")
    return "\n".join([
        r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Field & C$'$ (tree) & C (tree + RxNorm) & $\Delta$\\",
        r"\midrule", *filas[:-1], r"\bottomrule", r"\end{tabular}"])


def tabla_refuerzo() -> str:
    """
    Nivel alcanzado y refuerzo aportado, en el mismo cuadro.

    Dos decisiones de diseno, ambas por un motivo:

    1. El refuerzo se mide como C menos B, no como C menos A. C-A mezcla dos
       intervenciones -quitar el marcado presentacional y estructurar- y la
       primera se lleva la mayor parte en el campo del organo, de modo que
       atribuirla al andamiaje seria atribuirle merito ajeno.

    2. El delta va acompanado del nivel desde el que se parte. Un +1.7 en un
       extractor que se queda en 59 y un +1.4 en uno que llega a 72 no
       significan lo mismo: el segundo apenas necesita el andamiaje, el primero
       no consigue aprovecharlo. Un delta pequeno por si solo no distingue
       suficiencia de insuficiencia, y presentarlo aislado invita a esa
       confusion.
    """
    d = pd.read_csv(MATRIZ / f"matriz_ablacion_{MODO}.csv")
    d = d[d.estrategia == "auto"]
    piv = d.pivot_table(index=["extractor", "campo"], columns="condicion",
                        values="macro_f1")
    cond = pd.read_csv(MATRIZ / f"condicionales_por_celda{SUF}.csv")
    cond = cond[cond.campo == "sistema_dado_reaccion"].pivot_table(
        index="extractor", columns="condicion", values="macro")

    def bloque(que: str) -> list[str]:
        filas = []
        for ext, eti in EXTRACTORES:
            celdas = []
            for campo, _ in CAMPOS:
                if (ext, campo) not in piv.index:
                    celdas.append("--"); continue
                r = piv.loc[(ext, campo)]
                if que == "nivel":
                    celdas.append(_f(r["C"] * 100))
                else:
                    celdas.append(_f((r["C"] - r["B"]) * 100, signo=True)
                                  if pd.notna(r.get("B")) else "--")
            q = cond.loc[ext] if ext in cond.index else None
            if q is None:
                celdas.append("--")
            elif que == "nivel":
                celdas.append(_f(q["C"]))
            else:
                celdas.append(_f(q["C"] - q["B"], signo=True)
                              if pd.notna(q.get("B")) else "--")
            filas.append(rf"{eti} & " + " & ".join(celdas) + r"\\")
        return filas

    cab = " & ".join(e for _, e in CAMPOS)
    return "\n".join([
        r"\begin{tabular}{@{}lrrrr|r@{}}", r"\toprule",
        rf"Extractor & {cab} & SOC$\mid$ADR\\",
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\emph{Level attained with the full "
        r"scaffolding (condition C)}}\\",
        *bloque("nivel"),
        r"\addlinespace",
        r"\multicolumn{6}{@{}l}{\emph{Reinforcement contributed by the "
        r"scaffolding ($\Delta$ C$-$B)}}\\",
        *bloque("delta"),
        r"\bottomrule", r"\end{tabular}"])


def tabla_calibracion() -> str:
    """
    Calibracion del volumen: razon entre reacciones predichas y anotadas.

    Se calcula con dos recuentos por documento, asi que no interviene el
    emparejador. Es la unica medida de la matriz inmune a todo lo discutido en
    las secciones de robustez y adjudicacion.
    """
    import json
    import statistics as st
    filas = []
    for ext, eti in EXTRACTORES:
        celdas = []
        for cond in ("A", "B", "C"):
            f = EVALUACIONES / f"{ext}__{cond}__{MODO}.json"
            if not f.exists():
                celdas.append("-- & -- & --"); continue
            doc = json.loads(f.read_text(encoding="utf-8"))["por_medicamento"]
            r = sorted(d["n_pred"] / d["n_gt"] for d in doc)
            q = st.quantiles(r, n=4)
            fuera = sum(1 for x in r if not 0.5 <= x <= 1.5)
            celdas.append(f"{st.median(r):.2f} & {q[2] - q[0]:.2f} & "
                          f"{fuera}/{len(r)}")
        filas.append(rf"{eti} & " + " & ".join(celdas) + r"\\")
    sub = " & ".join([r"Med. & IQR & Out"] * 3)
    return "\n".join([
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
        r"& \multicolumn{3}{c}{A  raw HTML} & \multicolumn{3}{c}{B  flat text}"
        r" & \multicolumn{3}{c}{C  tree}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        rf"Extractor & {sub}\\", r"\midrule", *filas,
        r"\bottomrule", r"\end{tabular}"])


def tabla_gazetteer() -> str:
    """
    Apendice del vocabulario externo: el mismo extractor con dos diccionarios.

    El gazetteer NO va en la matriz principal porque no comparte procedencia de
    vocabulario con el lexico inducido y ponerlos como filas contiguas invita a
    leerlos como pares comparables. Lo que la tabla sostiene es una sola cosa:
    el nivel cambia y el contraste B->C no.
    """
    d = pd.read_csv(MATRIZ / f"matriz_ablacion_{MODO}.csv")
    d = d[d.estrategia == "auto"]
    piv = d.pivot_table(index=["extractor", "campo"], columns="condicion",
                        values="macro_f1") * 100
    cond = pd.read_csv(MATRIZ / f"condicionales_por_celda{SUF}.csv")
    cond = cond[cond.campo == "sistema_dado_reaccion"].pivot_table(
        index="extractor", columns="condicion", values="macro")
    cuales = [("lexico-inducido", r"Induced lexicon (962 terms)"),
              ("lexico-gazetteer", r"SNOMED gazetteer (158{,}951 terms)")]
    filas = []
    for ext, eti in cuales:
        celdas = []
        for campo in ("ADR", "ADR+SOC+Frec."):
            r = piv.loc[(ext, campo)]
            celdas += [_f(r["B"]), _f(r["C"]), _f(r["C"] - r["B"], signo=True)]
        q = cond.loc[ext]
        celdas += [_f(q["B"]), _f(q["C"]), _f(q["C"] - q["B"], signo=True)]
        filas.append(rf"{eti} & " + " & ".join(celdas) + r"\\")
    sub = " & ".join([r"B & C & $\Delta$"] * 3)
    return "\n".join([
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
        r"& \multicolumn{3}{c}{ADR detection} "
        r"& \multicolumn{3}{c}{Complete triple} "
        r"& \multicolumn{3}{c}{SOC$\mid$ADR}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        rf"Vocabulary & {sub}\\", r"\midrule", *filas,
        r"\bottomrule", r"\end{tabular}"])


def tabla_descomposicion_macro() -> str:
    """
    La version MACRO de la descomposicion, que es la que publica el manuscrito.

    Hasta ahora este fichero estaba congelado a mano con los numeros de 0,72 y
    ningun guion lo regeneraba, de modo que no seguia a los datos. Las columnas
    del organo y de la frecuencia salen del CSV de condicionales (que es lo que
    el evaluador llama macro_precision_condicional); la columna conjunta no
    existe en ese CSV y se calcula aqui con la misma definicion: por documento,
    los tripletes completos entre las reacciones emparejadas, promediando los 26
    documentos con los ceros incluidos. Verificado contra el fichero publicado.
    """
    import json
    d = pd.read_csv(MATRIZ / f"matriz_ablacion_{MODO}.csv")
    d = d[d.estrategia == "auto"]
    piv = d.pivot_table(index=["extractor", "campo"], columns="condicion",
                        values="macro_f1") * 100
    cond = pd.read_csv(MATRIZ / f"condicionales_por_celda{SUF}.csv")
    cond = cond[cond.condicion == "C"].pivot_table(
        index="extractor", columns="campo", values="macro")

    def conjunta(ext: str) -> float | None:
        f = EVALUACIONES / f"{ext}__C__{MODO}.json"
        if not f.exists():
            return None
        pm = json.loads(f.read_text(encoding="utf-8"))["por_medicamento"]
        v = []
        for doc in pm:
            m = doc["metricas"]
            n = m["sistema_dado_reaccion"]["n_matcheadas"]
            v.append(m["reaccion+sistema+frecuencia"]["TP"] / n if n else 0.0)
        return sum(v) / len(v) * 100 if v else None

    filas, nums = [], []
    for ext, eti in EXTRACTORES:
        if (ext, "ADR") not in piv.index:
            continue
        v = [piv.loc[(ext, "ADR"), "C"],
             cond.loc[ext, "sistema_dado_reaccion"],
             cond.loc[ext, "frecuencia_dado_reaccion"],
             conjunta(ext),
             piv.loc[(ext, "ADR+SOC+Frec."), "C"]]
        filas.append(rf"{eti} & " + " & ".join(_f(x) for x in v) + r"\\")
        if not ext.startswith("lexico"):           # el rango es entre LLM
            nums.append(v)
    # El rango se calcula sobre los valores YA redondeados, para que cuadre con
    # las celdas que el lector tiene delante.
    nums = [[round(x, 1) for x in fila] for fila in nums]
    rango = [max(c) - min(c) for c in zip(*nums)]
    return "\n".join([
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"& & \multicolumn{3}{c}{Of the reactions located, \% with} & \\",
        r"\cmidrule(lr){3-5}",
        r"Extractor & Detection & SOC & frequency & both & Triple\\",
        r"& $F_1$ & correct & correct & correct & $F_1$\\",
        r"\midrule", *filas, r"\midrule",
        r"\emph{Range, language models} & " + " & ".join(_f(x) for x in rango) + r"\\",
        r"\bottomrule", r"\end{tabular}"])


def tabla_descomposicion() -> str:
    """
    Por que el triplete no converge aunque la atribucion del organo si.

    De las reacciones que cada extractor localiza bajo el arbol, que proporcion
    recibe el organo correcto, cual la frecuencia correcta y cual las dos. Las
    tres comparten denominador -- las reacciones halladas -- asi que son
    comparables entre si, que es justamente lo que permite senalar al campo
    responsable de la divergencia.
    """
    import json
    filas = []
    for ext, eti in EXTRACTORES:
        f = EVALUACIONES / f"{ext}__C__{MODO}.json"
        if not f.exists():
            continue
        g = json.loads(f.read_text(encoding="utf-8"))["metricas_globales"]
        m, tp = g["micro"], g["micro"]["reaccion"]["TP"]
        filas.append((eti,
                      _f(g["macro"]["reaccion"]["F1"] * 100),
                      _f(m["reaccion+sistema"]["TP"] / tp * 100),
                      _f(m["reaccion+frecuencia"]["TP"] / tp * 100),
                      _f(m["reaccion+sistema+frecuencia"]["TP"] / tp * 100),
                      _f(g["macro"]["reaccion+sistema+frecuencia"]["F1"] * 100)))
    cuerpo = [rf"{a} & {b} & {c} & {d} & {e} & {f}\\" for a, b, c, d, e, f in filas]
    # Amplitud sobre los extractores neuronales, que es la comparacion del texto.
    neur = filas[-4:]
    amp = []
    for i in range(1, 6):
        v = [float(x[i].replace("$-$", "-")) for x in neur]
        amp.append(_f(max(v) - min(v)))
    return "\n".join([
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"& & \multicolumn{3}{c}{Of the reactions located, \% with} & \\",
        r"\cmidrule(lr){3-5}",
        r"Extractor & Detection & organ & frequency & both & Triple\\",
        r"& $F_1$ & correct & correct & correct & $F_1$\\",
        r"\midrule", *cuerpo, r"\midrule",
        r"\emph{Range, neural extractors} & " + " & ".join(amp) + r"\\",
        r"\bottomrule", r"\end{tabular}"])


def conteos_adjudicacion() -> dict:
    """
    Cuenta la revision ciega desde su registro, sin constantes a mano.

    Lee el veredicto del farmaceutico en muestra_emparejador.xlsx (hoja
    'anotado') y lo cruza con clave_muestra.csv, que dice a que estrato
    pertenece cada par. 's' = misma reaccion, 'n' = distinta, 'd' = dudosa.

    En el estrato 'aceptado' el emparejador afirma que son la misma reaccion,
    asi que el adjudicador le da la razon cuando responde 's'. En el estrato
    'rechazado' afirma lo contrario, y le da la razon cuando responde 'n'.
    """
    libro = AQUI.parent / "muestra_emparejador.xlsx"
    clave = AQUI.parent / "clave_muestra.csv"
    rev = pd.read_excel(libro, sheet_name="anotado")
    k = pd.read_csv(clave)
    m = rev[["id", "¿misma reacción? (s/n/d)"]].merge(
        k[["id", "decision", "score"]], on="id")
    v = m["¿misma reacción? (s/n/d)"].astype(str).str.strip().str.lower()
    # El veredicto del farmaceutico es sobre el PAR y no depende del umbral; lo
    # que el umbral decide es el estrato. Por eso el estrato se reconstruye aqui
    # desde el coseno en lugar de leer la columna 'decision', que quedo fijada al
    # umbral de entonces. El evaluador compara el coseno redondeado a dos
    # decimales, asi que la comparacion se hace igual. A 0,72 esto reproduce la
    # columna 'decision' en los 410 pares, comprobado.
    estrato = pd.Series(["aceptado" if s >= UMBRAL_PUB else "rechazado"
                         for s in m["score"].round(2)], index=m.index)
    tab = pd.crosstab(estrato, v)
    a, r = tab.loc["aceptado"], tab.loc["rechazado"]
    return {
        "aceptados":  {"n": int(a.sum()), "de_acuerdo": int(a.get("s", 0)),
                       "en_contra": int(a.get("n", 0)), "dudosa": int(a.get("d", 0))},
        "rechazados": {"n": int(r.sum()), "de_acuerdo": int(r.get("n", 0)),
                       "en_contra": int(r.get("s", 0)), "dudosa": int(r.get("d", 0))},
    }


def tabla_adjudicacion() -> str:
    """La adjudicacion manual del emparejador, en forma de tabla."""
    c = conteos_adjudicacion()
    a, r = c["aceptados"], c["rechazados"]
    tot = {k: a[k] + r[k] for k in a}
    fila = (lambda eti, d:
            rf"{eti} & {d['n']} & {d['de_acuerdo']} & {d['en_contra']} & {d['dudosa']}\\")
    return "\n".join([
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r" & & \multicolumn{3}{c}{Adjudicator}\\",
        r"\cmidrule(l){3-5}",
        r"Matcher decision & Pairs & Agrees & Disagrees & Unsure\\",
        r"\midrule",
        fila(r"Accepted (non-literal)", a),
        fila(r"Left unmatched", r),
        r"\midrule",
        fila(r"\emph{Total adjudicated}", tot),
        r"\bottomrule", r"\end{tabular}"])


def tabla_replicas() -> str:
    """
    Dos corridas de la misma celda: la resolucion del experimento.

    Entrada identica, decodificacion greedy. La diferencia entre ambas acota lo
    que un incremento de una sola corrida puede significar.
    """
    import json
    import statistics as st
    a = EVALUACIONES / f"mistral-nemo-12b__C__{MODO}.json"
    b = EVALUACIONES / f"mistral-nemo-12b__Crep2__{MODO}.json"
    if not b.exists():
        return "% réplica sin evaluar\n"
    d1, d2 = (json.loads(x.read_text(encoding="utf-8")) for x in (a, b))
    filas = []
    for k, eti in (("reaccion", "Reaction detection"),
                   ("sistema_individual", "Organ system"),
                   ("frecuencia_individual", "Frequency"),
                   ("reaccion+sistema+frecuencia", "Complete triple")):
        m1 = d1["metricas_globales"]["macro"][k]["F1"] * 100
        m2 = d2["metricas_globales"]["macro"][k]["F1"] * 100
        filas.append(rf"{eti} & {_f(m1)} & {_f(m2)} & {_f(abs(m1 - m2))}\\")
    c1, c2 = (x["metricas_globales"]["condicional"]["sistema_dado_reaccion"]
              ["macro_precision_condicional"] * 100 for x in (d1, d2))
    filas.append(rf"\emph{{Organ given reaction}} & {_f(c1)} & {_f(c2)} & "
                 rf"{_f(abs(c1 - c2))}\\")
    p1 = sum(x["n_pred"] for x in d1["por_medicamento"])
    p2 = sum(x["n_pred"] for x in d2["por_medicamento"])
    filas.append(r"\midrule")
    filas.append(rf"\emph{{Reactions emitted (count)}} & {p1} & {p2} & "
                 rf"{abs(p1 - p2)}\\")
    return "\n".join([
        r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Metric & Run 1 & Run 2 & Difference\\", r"\midrule",
        *filas, r"\bottomrule", r"\end{tabular}"])


def tabla_significancia() -> str:
    """
    Contraste pareado por documento para cada extractor.

    El estadistico que publica el articulo es una MEDIA sobre los 26 documentos
    (macro), asi que la inferencia que le corresponde es sobre la media: el
    intervalo bootstrap de la diferencia pareada. Se anade un Wilcoxon de rangos
    con signo como comprobacion libre de distribucion, con la salvedad de que
    contrasta la mediana y no la media; cuando los dos discrepan, la discrepancia
    es informativa y no un problema -- indica que el efecto se concentra en una
    minoria de documentos.
    """
    import json
    import numpy as np
    from scipy.stats import wilcoxon

    def por_doc(e, c):
        f = EVALUACIONES / f"{e}__{c}__{MODO}.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))["por_medicamento"]
        return {x["codigo"]: 100 * x["metricas"]["reaccion+sistema+frecuencia"]["F1"]
                for x in d}

    rng = np.random.default_rng(20261027)
    filas, ps = [], []
    for ext, eti in EXTRACTORES:
        for base in ("A", "B"):
            a, b = por_doc(ext, base), por_doc(ext, "C")
            if a is None or b is None:
                continue
            docs = sorted(a)
            x = np.array([b[k] - a[k] for k in docs])
            idx = rng.integers(0, len(x), size=(10000, len(x)))
            lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
            _, p = wilcoxon(x, zero_method="wilcox", alternative="two-sided")
            filas.append([eti, f"C$-$A" if base == "A" else f"C$-$B",
                          _f(x.mean(), signo=True), f"[{lo:.1f}, {hi:.1f}]",
                          _f(float(np.median(x)), signo=True),
                          f"{int((x > 0).sum())}/{len(x)}", p])
            ps.append(p)

    # Holm-Bonferroni sobre la familia de contrastes.
    orden = sorted(range(len(ps)), key=lambda i: ps[i])
    m, prev = len(ps), 0.0
    for rango, i in enumerate(orden):
        prev = max(prev, min(1.0, ps[i] * (m - rango)))
        filas[i].append(prev)

    cuerpo = []
    for f in filas:
        p_crudo = f"{f[6]:.3f}" if f[6] >= 0.001 else "$<$0.001"
        p_holm = f"{f[7]:.3f}" if f[7] >= 0.001 else "$<$0.001"
        cuerpo.append(" & ".join(f[:6] + [p_crudo, p_holm]) + r"\\")
    return "\n".join([
        r"\begin{tabular}{@{}llrcrrrr@{}}", r"\toprule",
        r"Extractor & Contrast & Mean & 95\% CI & Median & Docs & $p$ & "
        r"$p$ Holm\\",
        r"& & $\Delta$ & (bootstrap) & $\Delta$ & improved & & \\",
        r"\midrule", *cuerpo, r"\bottomrule", r"\end{tabular}"])


def tabla_robustez_triplete() -> str:
    """
    La robustez del umbral sobre el CRITERIO PRINCIPAL, el triplete completo.

    tab:robustez mide la ganancia en precision condicional del SOC; esta mide lo
    mismo sobre el triplete, que es lo que el articulo publica como resultado.
    Se deriva de curva_umbral.csv restando la condicion C menos la entrada sin
    estructura (A para los modelos de lenguaje, B para los diccionarios). Sin
    columna de segundo emparejador: el barrido de SapBERT no esta calculado.
    La columna del umbral publicado va en negrita.
    """
    cu = pd.read_csv(MATRIZ / "curva_umbral.csv")
    umbrales = sorted(cu.umbral.unique())
    filas = []
    for ext, eti in EXTRACTORES:
        s = cu[cu.extractor == ext]
        if s.empty:
            continue
        base = "B" if ext.startswith("lexico") else "A"
        celdas = []
        for u in umbrales:
            c = s[(s.condicion == "C") & (s.umbral == u)]["f1_triplete"]
            a = s[(s.condicion == base) & (s.umbral == u)]["f1_triplete"]
            if c.empty or a.empty:
                celdas.append("--")
                continue
            v = _f(float(c.iloc[0]) - float(a.iloc[0]), signo=True)
            celdas.append(rf"\textbf{{{v}}}" if abs(u - UMBRAL_PUB) < 1e-9 else v)
        filas.append(rf"{eti} & " + " & ".join(celdas) + r"\\")
    cab = " & ".join(rf"\textbf{{{u:.2f}}}" if abs(u - UMBRAL_PUB) < 1e-9
                     else f"{u:.2f}" for u in umbrales)
    return "\n".join([
        rf"\begin{{tabular}}{{@{{}}l{'r' * len(umbrales)}@{{}}}}", r"\toprule",
        rf"& \multicolumn{{{len(umbrales)}}}{{c}}{{Matcher similarity threshold}}\\",
        rf"\cmidrule(l){{2-{len(umbrales) + 1}}}",
        rf"Extractor & {cab}\\", r"\midrule", *filas,
        r"\bottomrule", r"\end{tabular}"])


def tabla_significancia_completa() -> str:
    """
    Los TRECE contrastes del diseno, sobre los tres endpoints.

    La tabla corta solo publica C$-$A y C$-$B sobre el triplete (nueve filas),
    mientras el pie del manuscrito promete trece contrastes corregidos por
    separado en cada endpoint y el texto de Resultados discute ademas el paso
    B$-$A. Los trece son: B$-$A para los cuatro modelos de lenguaje, C$-$B para
    esos cuatro mas el diccionario (que no tiene condicion A), y C$-$A para los
    cuatro. Holm se aplica dentro de cada endpoint, sobre sus trece.
    """
    import json
    import numpy as np
    from scipy.stats import wilcoxon

    ENDPOINTS = [
        ("Complete triple $F_1$",
         lambda m: 100 * m["reaccion+sistema+frecuencia"]["F1"]),
        (r"Conditional SOC precision (SOC$\mid$ADR)",
         lambda m: 100 * m["sistema_dado_reaccion"]["precision_condicional"]),
        (r"Conditional frequency precision (Freq.$\mid$ADR)",
         lambda m: 100 * m["frecuencia_dado_reaccion"]["precision_condicional"]),
    ]
    LLM = [e for e, _ in EXTRACTORES if not e.startswith("lexico")]
    CONTRASTES = ([(e, "B", "A") for e in LLM]
                  + [(e, "C", "B") for e, _ in EXTRACTORES]
                  + [(e, "C", "A") for e in LLM])
    ETI = dict(EXTRACTORES)

    def por_doc(e, c, valor):
        f = EVALUACIONES / f"{e}__{c}__{MODO}.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))["por_medicamento"]
        return {x["codigo"]: valor(x["metricas"]) for x in d}

    bloques = []
    for nombre_ep, valor in ENDPOINTS:
        rng = np.random.default_rng(20261027)
        filas, ps = [], []
        for ext, alto, bajo in CONTRASTES:
            a, b = por_doc(ext, bajo, valor), por_doc(ext, alto, valor)
            if a is None or b is None:
                continue
            docs = sorted(set(a) & set(b))
            x = np.array([b[k] - a[k] for k in docs])
            idx = rng.integers(0, len(x), size=(10000, len(x)))
            lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
            if np.allclose(x, 0):
                p = 1.0
            else:
                _, p = wilcoxon(x, zero_method="wilcox", alternative="two-sided")
            filas.append([ETI[ext], rf"{alto}$-${bajo}",
                          _f(x.mean(), signo=True), f"[{lo:.1f}, {hi:.1f}]",
                          _f(float(np.median(x)), signo=True),
                          f"{int((x > 0).sum())}/{len(x)}", p])
            ps.append(p)
        # Holm-Bonferroni dentro del endpoint, sobre sus trece contrastes.
        orden = sorted(range(len(ps)), key=lambda i: ps[i])
        m, prev = len(ps), 0.0
        for rango, i in enumerate(orden):
            prev = max(prev, min(1.0, ps[i] * (m - rango)))
            filas[i].append(prev)
        cuerpo = [rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{nombre_ep}}} "
                  rf"({len(filas)} contrasts)}}\\"]
        for f in filas:
            p_crudo = f"{f[6]:.3f}" if f[6] >= 0.001 else "$<$0.001"
            p_holm = f"{f[7]:.3f}" if f[7] >= 0.001 else "$<$0.001"
            if f[7] < 0.05:
                p_holm = rf"\textbf{{{p_holm}}}"
            cuerpo.append(r"\quad " + " & ".join(f[:6] + [p_crudo, p_holm]) + r"\\")
        bloques.append("\n".join(cuerpo))

    return "\n".join([
        r"\begin{tabular}{@{}llrcrrrr@{}}", r"\toprule",
        r"Extractor & Contrast & Mean & 95\% CI & Median & Docs & $p$ & "
        r"$p$ Holm\\",
        r"& & $\Delta$ & (bootstrap) & $\Delta$ & improved & & \\",
        r"\midrule",
        ("\n" + r"\addlinespace" + "\n").join(bloques),
        r"\bottomrule", r"\end{tabular}"])


def tabla_coste() -> str:
    """Coste, latencia y truncamiento por celda."""
    d = pd.read_csv(MATRIZ / "telemetria.csv")
    d = d[d.estrategia == "auto"]
    filas = []
    for ext, eti in EXTRACTORES:
        sub = d[d.extractor == ext]
        if sub.empty:
            continue
        filas.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{eti}}}}}\\")
        for cond, c_eti in CONDICIONES:
            r = sub[sub.condicion == cond]
            if r.empty:
                continue
            r = r.iloc[0]
            coste = r.coste_total_usd
            coste_txt = "--" if pd.isna(coste) or coste == 0 else f"{coste:.2f}"
            filas.append(
                rf"\quad {c_eti} & {int(r.n_documentos)} & {r.pct_truncado:.1f} & "
                rf"{r.latencia_mediana_s:.1f} & {coste_txt}\\")
        filas.append(r"\addlinespace")
    return "\n".join([
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Condition & Docs & Trunc.\ (\%) & Median lat.\ (s) & Cost (USD)\\",
        r"\midrule", *filas[:-1], r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    regenerar_condicionales()
    tablas = {
        "matriz_semantico": tabla_matriz(MODO),
        "matriz_exacto":    tabla_matriz("exacto"),
        "condicional":      tabla_condicional(),
        "refuerzo":         tabla_refuerzo(),
        "robustez":         tabla_robustez(),
        "robustez_triplete": tabla_robustez_triplete(),
        "calibracion":      tabla_calibracion(),
        "gazetteer":        tabla_gazetteer(),
        "descomposicion":   tabla_descomposicion(),
        "descomposicion_macro": tabla_descomposicion_macro(),
        "adjudicacion":     tabla_adjudicacion(),
        "replicas":         tabla_replicas(),
        "significancia":    tabla_significancia(),
        "significancia_completa": tabla_significancia_completa(),
        "coste":            tabla_coste(),
    }
    for nombre, cuerpo in tablas.items():
        destino = SALIDA / f"{nombre}.tex"
        destino.write_text(cuerpo + "\n", encoding="utf-8")
        print(f"-> {destino.relative_to(AQUI.parent)}  ({len(cuerpo.splitlines())} líneas)")


if __name__ == "__main__":
    main()
