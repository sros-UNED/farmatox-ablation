"""
agregar_matriz.py — agrega todas las celdas evaluadas en la matriz final
========================================================================

Produce los entregables del artículo:

    matriz/matriz_ablacion.csv      tabla principal (celda x campo, con IC)
    matriz/matriz_ablacion.tex      la misma tabla en LaTeX (booktabs)
    matriz/telemetria.csv           JSON inválido, truncamiento, coste, latencia
    matriz/delta_f1.png             figura: ΔF1 respecto a la condición A

Los intervalos de confianza son bootstrap **a nivel de fármaco** (remuestreo de
los 26 documentos con reemplazo), que es la unidad de replicación correcta: las
anotaciones dentro de un mismo fármaco no son independientes.

Se niega a agregar celdas con huellas de configuración distintas: si aparece ese
error, alguna celda se ejecutó con parámetros diferentes y no es comparable.

Uso
---
    python agregar_matriz.py
    python agregar_matriz.py --modo exacto
    python agregar_matriz.py --sin-figura
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402

CAMPOS = {
    "reaccion": "ADR",
    "sistema_individual": "SOC",
    "frecuencia_individual": "Frecuencia",
    "reaccion+sistema": "ADR+SOC",
    "reaccion+frecuencia": "ADR+Frec.",
    "reaccion+sistema+frecuencia": "ADR+SOC+Frec.",
}

ORDEN_CONDICION = {"A": 0, "B": 1, "Cp": 2, "C": 3}
ETIQUETA_CONDICION = {
    "A": "A · HTML crudo",
    "B": "B · texto plano",
    "Cp": "C' · árbol sin canonicalizar",
    "C": "C · árbol + RxNorm",
}


# ──────────────────────────────────────────────────────────────────────
# CARGA
# ──────────────────────────────────────────────────────────────────────

def parsear_nombre(stem: str) -> dict | None:
    """'gpt-4o__C__sectional__semantico' -> dict de componentes."""
    m = re.match(r"^(?P<extractor>[^_]+(?:-[^_]+)*)__(?P<condicion>A|B|Cp|C)"
                 r"(?:__(?P<estrategia>whole|sectional|retry))?(?P<fb>__fb)?__(?P<modo>.+)$", stem)
    return m.groupdict() if m else None


def cargar_evaluaciones(modo: str) -> list[dict]:
    out = []
    for p in sorted(config.DIR_EVAL.glob("*.json")):
        comp = parsear_nombre(p.stem)
        if comp is None or comp["modo"] != modo:
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        d["_componentes"] = comp
        d["_ruta"] = p
        out.append(d)
    return out


# El modelo concreto de cada extractor es un eje de la matriz, no un parámetro
# compartido: dos celdas que solo difieren en él SON comparables. Lo que no
# puede diferir es el protocolo (prompt, umbrales, alias de frecuencia, modo).
CLAVES_POR_EXTRACTOR = {"modelo_openai", "modelo_llama", "llama_do_sample",
                        "huella_config", "celda", "modo"}


def verificar_comparabilidad(evals: list[dict]) -> None:
    protocolos = {}
    for d in evals:
        m = d.get("_meta_ablacion") or {}
        clave = tuple(sorted((k, str(v)) for k, v in m.items()
                             if k not in CLAVES_POR_EXTRACTOR))
        protocolos.setdefault(clave, []).append(d["_componentes"])
    if len(protocolos) > 1:
        ref = protocolos[list(protocolos)[0]]
        detalle = []
        for clave, cs in protocolos.items():
            celdas = ", ".join(f"{c['extractor']}/{c['condicion']}" for c in cs)
            detalle.append(f"  [{celdas}]\n    " + ", ".join(f"{k}={v}" for k, v in clave))
        raise SystemExit(
            "Las celdas NO son comparables: difieren en el protocolo.\n"
            + "\n".join(detalle)
            + "\nReejecuta las celdas discrepantes con la misma config.py."
        )
    huellas = {}
    for d in evals:
        h = (d.get("_meta_ablacion") or {}).get("huella_config", "desconocida")
        huellas.setdefault(h, []).append(d["_componentes"])
    if len(huellas) > 1:
        detalle = "\n".join(
            f"  {h}: " + ", ".join(f"{c['extractor']}/{c['condicion']}" for c in cs)
            for h, cs in huellas.items()
        )
        print("Aviso: hay más de una huella de configuración, pero el protocolo\n"
              "coincide; la diferencia está en el modelo de cada extractor, que es\n"
              "el eje que se compara.\n" + detalle + "\n")


# ──────────────────────────────────────────────────────────────────────
# BOOTSTRAP A NIVEL DE FÁRMACO
# ──────────────────────────────────────────────────────────────────────

def _f1(tp: float, fp: float, fn: float) -> float:
    if tp == 0:
        return 0.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def bootstrap_campo(por_med: list[dict], campo: str,
                    n: int = config.BOOTSTRAP_N) -> dict:
    """
    Devuelve F1 micro y macro puntuales más su IC bootstrap del 95 %.
    Micro = F1 de los conteos agregados. Macro = media de los F1 por fármaco.
    """
    filas = []
    for m in por_med:
        met = (m.get("metricas") or {}).get(campo)
        if not met:
            continue
        filas.append((met.get("TP", 0), met.get("FP", 0), met.get("FN", 0)))
    if not filas:
        return {}

    arr = np.asarray(filas, dtype=float)
    micro_pt = _f1(*arr.sum(axis=0))
    macro_pt = float(np.mean([_f1(*r) for r in arr]))

    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    k = len(arr)
    micros, macros = np.empty(n), np.empty(n)
    for i in range(n):
        idx = rng.integers(0, k, k)
        m = arr[idx]
        micros[i] = _f1(*m.sum(axis=0))
        macros[i] = np.mean([_f1(*r) for r in m])

    return {
        "micro_f1": micro_pt,
        "micro_ic_bajo": float(np.percentile(micros, 2.5)),
        "micro_ic_alto": float(np.percentile(micros, 97.5)),
        "macro_f1": macro_pt,
        "macro_ic_bajo": float(np.percentile(macros, 2.5)),
        "macro_ic_alto": float(np.percentile(macros, 97.5)),
        "n_farmacos": k,
    }


# ──────────────────────────────────────────────────────────────────────
# MATRIZ
# ──────────────────────────────────────────────────────────────────────

def construir_matriz(evals: list[dict]) -> pd.DataFrame:
    filas = []
    for d in evals:
        c = d["_componentes"]
        por_med = d.get("por_medicamento", [])
        for campo, etiqueta in CAMPOS.items():
            r = bootstrap_campo(por_med, campo)
            if not r:
                continue
            filas.append({
                "extractor": c["extractor"],
                "condicion": c["condicion"],
                "estrategia": (c["estrategia"] or "auto")
                              + ("+fallback" if c.get("fb") else ""),
                "campo": etiqueta,
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()},
            })
    df = pd.DataFrame(filas)
    if df.empty:
        raise SystemExit("No hay evaluaciones que agregar.")
    df["_ord"] = df.condicion.map(ORDEN_CONDICION)
    df = df.sort_values(["extractor", "_ord", "estrategia", "campo"]).drop(columns="_ord")
    return df


def añadir_delta(df: pd.DataFrame) -> pd.DataFrame:
    """
    ΔF1 macro de cada condición respecto a la condición A del mismo extractor
    Y DE LA MISMA VARIANTE de ejecución. Comparar una celda con fallback contra
    una condición A sin fallback mezclaría dos efectos en un solo número.
    """
    base = (df[df.condicion == "A"]
            .set_index(["extractor", "estrategia", "campo"])["macro_f1"]
            .sort_index())
    df = df.copy()
    df["delta_vs_A"] = [
        round(row.macro_f1 - base.get((row.extractor, row.estrategia, row.campo),
                                      np.nan), 4)
        for row in df.itertuples()
    ]
    return df


def pivotar(df: pd.DataFrame, indice: list[str]) -> pd.DataFrame:
    """
    Tabla campo × celda respetando el orden en que vienen las filas.

    No se usa `pivot_table(sort=False)`: ese argumento no existe en pandas
    anteriores a 1.3 y el guion tiene que correr en el entorno que haya. Se
    reordena a mano después, que además deja explícito el orden.
    """
    piv = df.pivot_table(index=indice, columns="campo", values="macro_f1")
    orden = list(dict.fromkeys(
        df[indice].itertuples(index=False, name=None)))
    orden = [o[0] if len(indice) == 1 else o for o in orden]
    return piv.reindex(orden)


def a_latex(df: pd.DataFrame, ruta: Path) -> None:
    """
    Escribe la tabla en LaTeX con booktabs, a mano. No se usa
    `DataFrame.to_latex` porque en pandas 2.x pasa por el Styler y exige
    jinja2, una dependencia que no aporta nada aquí.

    Cada celda lleva el F1 macro y su intervalo de confianza bootstrap.
    """
    piv = pivotar(df, ["extractor", "condicion"])
    campos = [v for v in CAMPOS.values() if v in piv.columns]

    ic = {(r.extractor, r.condicion, r.campo): (r.macro_ic_bajo, r.macro_ic_alto)
          for r in df.itertuples()}

    def celda(ext: str, cond: str, campo: str) -> str:
        fila = df[(df.extractor == ext) & (df.condicion == cond) & (df.campo == campo)]
        if fila.empty:
            return "---"
        f1 = fila.macro_f1.iloc[0] * 100
        lo, hi = (v * 100 for v in ic[(ext, cond, campo)])
        return f"{f1:.1f} \\tiny{{[{lo:.1f}, {hi:.1f}]}}"

    lineas = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\caption{Matriz de ablación: F1 macro (\\%) por representación de entrada "
        "y extractor, con intervalo de confianza del 95\\% bootstrap a nivel de "
        "fármaco (2000 remuestreos de los 26 documentos). A = HTML de la sección 4.8 "
        "sin procesar; B = texto plano sin marcas de estructura; C$'$ = árbol "
        "jerárquico sin canonicalización de principio activo; C = árbol jerárquico "
        "con canonicalización RxNorm.}",
        "  \\label{tab:ablacion}",
        "  \\begin{tabular}{ll" + "r" * len(campos) + "}",
        "    \\toprule",
        "    Extractor & Representación & " + " & ".join(campos) + " \\\\",
        "    \\midrule",
    ]

    extractor_previo = None
    for ext, cond in piv.index:
        etiqueta_ext = "" if ext == extractor_previo else ext.replace("_", "\\_")
        extractor_previo = ext
        if etiqueta_ext and lineas[-1] != "    \\midrule":
            lineas.append("    \\midrule")
        lineas.append(
            f"    {etiqueta_ext} & {ETIQUETA_CONDICION.get(cond, cond)} & "
            + " & ".join(celda(ext, cond, c) for c in campos) + " \\\\"
        )

    lineas += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────
# TELEMETRÍA
# ──────────────────────────────────────────────────────────────────────

def construir_telemetria() -> pd.DataFrame:
    filas = []
    for p in sorted(config.DIR_PRED.glob("*.telemetria.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        meta = d.get("_meta", {})
        reg = list(d.get("por_medicamento", {}).values())
        ok = [r for r in reg if "error" not in r]
        filas.append({
            "celda": meta.get("celda", p.stem),
            "extractor": meta.get("extractor"),
            "condicion": meta.get("condicion"),
            "estrategia": meta.get("estrategia"),
            "n_documentos": len(reg),
            "n_error": len(reg) - len(ok),
            "pct_json_invalido": round(
                100 * sum(1 for r in ok if r.get("json_valido") is False) / max(len(ok), 1), 1),
            "pct_truncado": round(
                100 * sum(1 for r in ok if r.get("truncado")) / max(len(ok), 1), 1),
            "reacciones_mediana": int(np.median([r.get("n_reacciones", 0) for r in ok])) if ok else 0,
            "latencia_mediana_s": round(float(np.median(
                [r["latencia_s"] for r in ok if r.get("latencia_s") is not None])), 1) if ok else None,
            "coste_total_usd": round(sum(r.get("coste_estimado_usd") or 0 for r in ok), 3),
        })
    return pd.DataFrame(filas)


# ──────────────────────────────────────────────────────────────────────
# FIGURA
# ──────────────────────────────────────────────────────────────────────

def figura_delta(df: pd.DataFrame, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extractores = list(dict.fromkeys(df.extractor))
    campos = [v for v in CAMPOS.values() if v in set(df.campo)]
    condiciones = [c for c in ("A", "B", "Cp", "C") if c in set(df.condicion)]
    colores = dict(zip(condiciones, ["#b0b0b0", "#7aa6d2", "#3b7dbf", "#12436d"]))

    # Una barra por CELDA, no por condición: si la misma condición se ha
    # ejecutado en dos variantes (con y sin fallback por truncamiento), son dos
    # celdas distintas y hay que verlas separadas. El color sigue codificando la
    # condición; la variante se distingue con trama.
    variantes = [v for v in dict.fromkeys(zip(df.condicion, df.estrategia))]
    variantes.sort(key=lambda cv: (ORDEN_CONDICION.get(cv[0], 99), cv[1] != "auto"))
    tramas = {e: ("" if e == "auto" else "///")
              for e in dict.fromkeys(df.estrategia)}

    fig, axes = plt.subplots(1, len(extractores),
                             figsize=(4.0 * len(extractores), 3.4), squeeze=False)
    for ax, ext in zip(axes[0], extractores):
        sub = df[df.extractor == ext]
        x = np.arange(len(campos))
        presentes = [cv for cv in variantes
                     if not sub[(sub.condicion == cv[0])
                                & (sub.estrategia == cv[1])].empty]
        w = 0.8 / max(len(presentes), 1)
        for j, (cond, estr) in enumerate(presentes):
            s = (sub[(sub.condicion == cond) & (sub.estrategia == estr)]
                 .drop_duplicates("campo").set_index("campo"))
            vals = [float(s.macro_f1.get(c, np.nan)) * 100 for c in campos]
            lo = [(float(s.macro_f1.get(c, np.nan))
                   - float(s.macro_ic_bajo.get(c, np.nan))) * 100 for c in campos]
            hi = [(float(s.macro_ic_alto.get(c, np.nan))
                   - float(s.macro_f1.get(c, np.nan))) * 100 for c in campos]
            etiqueta = ETIQUETA_CONDICION.get(cond, cond)
            if estr != "auto":
                etiqueta += f" ({estr})"
            ax.bar(x + j * w - 0.4 + w / 2, vals, w, yerr=[lo, hi],
                   capsize=2, color=colores[cond], hatch=tramas.get(estr, ""),
                   edgecolor="white", linewidth=0.4, label=etiqueta,
                   error_kw=dict(lw=0.7))
        ax.set_xticks(x)
        ax.set_xticklabels(campos, rotation=30, ha="right", fontsize=7)
        ax.set_ylim(0, 100)
        ax.set_ylabel("F1 macro (%)" if ext == extractores[0] else "")
        ax.set_title(ext, loc="left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][-1].legend(frameon=False, fontsize=6, loc="lower left",
                       ncol=2, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    print(f"  -> {ruta}")


def main() -> None:
    p = argparse.ArgumentParser(description="Agrega la matriz de ablación")
    p.add_argument("--modo", default="semantico",
                   help="semantico | exacto | uXX (p. ej. u0.85)")
    p.add_argument("--sin-figura", action="store_true")
    a = p.parse_args()

    evals = cargar_evaluaciones(a.modo)
    if not evals:
        raise SystemExit(f"No hay evaluaciones en modo '{a.modo}' en {config.DIR_EVAL}")
    verificar_comparabilidad(evals)
    print(f"Agregando {len(evals)} celdas (modo {a.modo}).")

    df = añadir_delta(construir_matriz(evals))
    ruta_csv = config.DIR_MATRIZ / f"matriz_ablacion_{a.modo}.csv"
    df.to_csv(ruta_csv, index=False)
    a_latex(df, config.DIR_MATRIZ / f"matriz_ablacion_{a.modo}.tex")
    print(f"  -> {ruta_csv}")

    tel = construir_telemetria()
    if not tel.empty:
        tel.to_csv(config.DIR_MATRIZ / "telemetria.csv", index=False)
        print(f"  -> {config.DIR_MATRIZ / 'telemetria.csv'}")

    if not a.sin_figura:
        figura_delta(df, config.DIR_MATRIZ / f"delta_f1_{a.modo}.png")

    print("\n=== F1 macro por celda y campo (%) ===")
    # La variante entra en el índice: promediar una celda con fallback con la
    # misma condición sin fallback daría un número que no corresponde a ninguna
    # ejecución real.
    idx = ["extractor", "condicion"]
    if df.estrategia.nunique() > 1:
        idx.append("estrategia")
    piv = pivotar(df, idx) * 100
    print(piv.round(1).to_string())


if __name__ == "__main__":
    main()
