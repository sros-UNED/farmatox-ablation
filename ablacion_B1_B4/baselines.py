"""
baselines.py — extractores NO generativos del eje 2 de la matriz (B4)
=====================================================================

Tres baselines, todos con la misma interfaz que `ejecutar_celda.py` y todos
evaluables tanto en la condición **B** (texto plano) como en **C** (árbol
jerárquico). Esa es la parte importante del diseño: si el andamiaje también
mejora a un extractor no generativo, la tesis del artículo deja de ser «esto
arregla un defecto de los LLM» y pasa a ser «la estructura previa beneficia a
cualquier extractor», que es más general y más defendible.

    lexico-gazetteer   Vocabulario externo + emparejamiento por coincidencia
                       más larga. Es el suelo sin red neuronal. Admite el
                       gazetteer SNOMED de SympTEMIST (abierto) y el volcado
                       de MedDRA en español (de suscripción).

    lexico-inducido    Vocabulario inducido de los OTROS 25 fármacos del ground
                       truth, en validación cruzada dejando uno fuera. No
                       necesita ningún recurso externo y es un baseline
                       supervisado honesto: mide cuánto de la tarea se resuelve
                       memorizando términos de reacción.

    bsc-zeroshot       NER biomédico en español (`PlanTL-GOB-ES/bsc-bio-ehr-es`
                       o un ajuste suyo sobre SympTEMIST/PharmaCoNER) en
                       transferencia cero-shot, y enlazado de cada mención al
                       vocabulario por similitud de embeddings.

En las tres, el SOC, la frecuencia y el principio activo NO se predicen: se
heredan del contexto. Y ahí está la diferencia entre condiciones:

    condición C   la herencia usa la jerarquía real del árbol (antepasados)
    condición B   sólo se puede usar la heurística ingenua de «el último
                  encabezado que he visto en el texto»

Uso
---
    python baselines.py --extractor lexico-inducido  --condicion C
    python baselines.py --extractor lexico-inducido  --condicion B
    python baselines.py --extractor lexico-gazetteer --condicion C \
        --gazetteer /ruta/symptemist_gazetteer.tsv
    python baselines.py --extractor bsc-zeroshot     --condicion C \
        --modelo-ner PlanTL-GOB-ES/bsc-bio-ehr-es-pharmaconer

Salida
------
    predicciones/<extractor>__<condicion>.json   (mismo formato que el LLM)
    predicciones/<extractor>__<condicion>.telemetria.json
"""

from __future__ import annotations

import argparse
import json
import html as html_mod
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from representaciones import codigos_ground_truth  # noqa: E402

sys.path.insert(0, str(config.BASE))

EXTRACTORES_BASELINE = ("lexico-gazetteer", "lexico-inducido", "bsc-zeroshot")

MODELO_NER_POR_DEFECTO = "PlanTL-GOB-ES/bsc-bio-ehr-es"
MODELO_EMB_POR_DEFECTO = config.MATCHER_MODELO


# ──────────────────────────────────────────────────────────────────────
# NORMALIZACIÓN (misma que usa el evaluador, para no introducir sesgo)
# ──────────────────────────────────────────────────────────────────────

def norm(t: str) -> str:
    if not t:
        return ""
    t = t.strip().lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ──────────────────────────────────────────────────────────────────────
# RECONOCIMIENTO DE CONTEXTO: SOC Y FRECUENCIA
# ──────────────────────────────────────────────────────────────────────

# Categorías de frecuencia de la EMA tal como aparecen en las fichas españolas.
_FREQ_PATRONES = [
    (re.compile(r"\bmuy\s+frecuent", re.I), "Muy frecuentes"),
    (re.compile(r"\bpoco\s+frecuent", re.I), "Poco frecuentes"),
    (re.compile(r"\bmuy\s+rara", re.I), "Muy raras"),
    (re.compile(r"\bfrecuencia\s+no\s+conocida", re.I), "Frecuencia no conocida"),
    (re.compile(r"\bno\s+conocida", re.I), "Frecuencia no conocida"),
    (re.compile(r"\bfrecuent", re.I), "Frecuentes"),
    (re.compile(r"\brara", re.I), "Raras"),
]


def detectar_frecuencia(linea: str) -> str | None:
    """La primera categoría que encaje, en orden de especificidad decreciente."""
    if len(linea) > 200:                        # un párrafo no es un encabezado
        return None
    for patron, etiqueta in _FREQ_PATRONES:
        if patron.search(linea):
            return etiqueta
    return None


def cargar_vocabulario_soc() -> dict[str, str]:
    """
    SOC reconocibles. Se reutiliza el diccionario del evaluador para que el
    baseline y la evaluación hablen exactamente el mismo idioma.
    """
    from vendor import farmatox_evaluador as ev

    vocab: dict[str, str] = {}
    for origen, destino in getattr(ev, "SOC_A_CIMA", {}).items():
        vocab[norm(origen)] = origen
        vocab[norm(destino)] = origen
    for k in getattr(ev, "_SOC_NORM", {}):
        vocab.setdefault(norm(k), k)
    return vocab


def detectar_soc(linea: str, vocab_soc: dict[str, str]) -> str | None:
    if len(linea) > 120:
        return None
    n = norm(linea)
    if n in vocab_soc:
        return vocab_soc[n]
    # encabezados del tipo "Trastornos gastrointestinales:" o con sufijos
    for clave, valor in vocab_soc.items():
        if n.startswith(clave) and len(n) - len(clave) < 12:
            return valor
    return None


def detectar_principio_activo(linea: str, pactivos: dict) -> str | None:
    if len(linea) > 120:
        return None
    n = norm(linea)
    for es, en in (pactivos or {}).items():
        if norm(es) and norm(es) in n:
            return en or es
    return None


# ──────────────────────────────────────────────────────────────────────
# VOCABULARIOS DE REACCIÓN
# ──────────────────────────────────────────────────────────────────────

def cargar_gazetteer(ruta: Path) -> set[str]:
    """
    Lee un gazetteer de términos. Formatos admitidos:

      · TSV/CSV con una columna de término ('term', 'texto', 'span', 'name',
        'nombre'): formato del gazetteer SNOMED de SympTEMIST y de los demás
        corpus de BSC.
      · Volcado de MedDRA en español (`llt.asc` / `pt.asc`): campos separados
        por '$', el término es el segundo campo.
      · Texto plano, un término por línea.
    """
    if not ruta.exists():
        raise SystemExit(f"No encuentro el gazetteer: {ruta}")

    terminos: set[str] = set()
    sufijo = ruta.suffix.lower()

    if sufijo in (".tsv", ".csv"):
        sep = "\t" if sufijo == ".tsv" else ","
        df = pd.read_csv(ruta, sep=sep, dtype=str, keep_default_na=False)
        cols = [c for c in df.columns
                if c.strip().lower() in ("term", "texto", "text", "span",
                                          "name", "nombre", "termino", "término")]
        if not cols:
            cols = [df.columns[1] if len(df.columns) > 1 else df.columns[0]]
        for c in cols:
            terminos.update(df[c].astype(str))
    elif sufijo == ".asc":                       # MedDRA
        for linea in ruta.read_text(encoding="latin-1").splitlines():
            partes = linea.split("$")
            if len(partes) > 1:
                terminos.add(partes[1])
    else:
        terminos.update(ruta.read_text(encoding="utf-8").splitlines())

    vocab = {norm(t) for t in terminos if t and 3 <= len(t.strip()) <= 80}
    print(f"Gazetteer {ruta.name}: {len(vocab):,} términos normalizados.")
    return vocab


_GT_CACHE: pd.DataFrame | None = None


def ground_truth() -> pd.DataFrame:
    """
    Ground truth leído con el MISMO cargador que usa el evaluador
    (`vendor.farmatox_evaluador.cargar_ground_truth`), que ya resuelve los
    nombres reales de las columnas del Excel —CODIGO, MEDICAMENTO, PACTIVO,
    REACADV, FRECUENCIA, SISTEMA— y normaliza la frecuencia. Reutilizarlo
    garantiza que el baseline y la evaluación lean el fichero igual.
    """
    global _GT_CACHE
    if _GT_CACHE is None:
        from vendor import farmatox_evaluador as ev
        _GT_CACHE = ev.cargar_ground_truth(config.GROUND_TRUTH_XLSX)
    return _GT_CACHE


def lexico_inducido(codigo_excluido: str) -> set[str]:
    """
    Vocabulario de reacciones tomado del ground truth de los OTROS fármacos.
    Deja fuera el fármaco que se está prediciendo: es validación cruzada
    dejando uno fuera, sin la cual el baseline sería circular.
    """
    df = ground_truth()
    otros = df[df["codigo"] != str(codigo_excluido).strip()]
    return {norm(t) for t in otros["reaccion"] if t and 3 <= len(str(t)) <= 80}


# ──────────────────────────────────────────────────────────────────────
# DETECCIÓN DE MENCIONES
# ──────────────────────────────────────────────────────────────────────

def menciones_por_vocabulario(texto: str, vocab: set[str],
                              max_palabras: int = 6) -> list[str]:
    """
    Coincidencia más larga sobre el texto normalizado. Recorre ventanas de
    n-gramas de mayor a menor y consume las posiciones ya cubiertas, de modo que
    'dolor abdominal superior' no genera además 'dolor abdominal' ni 'dolor'.
    """
    palabras = norm(texto).split()
    if not palabras:
        return []
    cubierto = [False] * len(palabras)
    encontradas: list[str] = []
    for n in range(min(max_palabras, len(palabras)), 0, -1):
        for i in range(len(palabras) - n + 1):
            if any(cubierto[i:i + n]):
                continue
            cand = " ".join(palabras[i:i + n])
            if cand in vocab:
                encontradas.append(cand)
                for j in range(i, i + n):
                    cubierto[j] = True
    return encontradas


class DetectorNER:
    """NER biomédico en español con enlazado al vocabulario por embeddings."""

    def __init__(self, modelo_ner: str, modelo_emb: str, vocab: set[str],
                 umbral: float) -> None:
        from sentence_transformers import SentenceTransformer
        from transformers import pipeline

        print(f"Cargando NER {modelo_ner} ...", flush=True)
        self.ner = pipeline("token-classification", model=modelo_ner,
                            aggregation_strategy="simple")
        print(f"Cargando embeddings {modelo_emb} ...", flush=True)
        self.emb = SentenceTransformer(modelo_emb)
        self.vocab = sorted(vocab)
        self.umbral = umbral
        if self.vocab:
            self.M = self.emb.encode(self.vocab, normalize_embeddings=True,
                                     show_progress_bar=False, batch_size=256)
        else:
            self.M = None

    def __call__(self, texto: str) -> list[str]:
        if not texto.strip():
            return []
        trozos = [texto[i:i + 2000] for i in range(0, len(texto), 2000)]
        bruto: list[str] = []
        for t in trozos:
            for e in self.ner(t):
                s = str(e.get("word", "")).strip()
                if 3 <= len(s) <= 80:
                    bruto.append(s)
        if not bruto:
            return []
        if self.M is None:                        # sin vocabulario: se devuelve el span
            return [norm(s) for s in bruto]

        V = self.emb.encode(bruto, normalize_embeddings=True,
                            show_progress_bar=False, batch_size=128)
        sim = V @ self.M.T
        salida = []
        for i in range(len(bruto)):
            j = int(sim[i].argmax())
            if float(sim[i][j]) >= self.umbral:
                salida.append(self.vocab[j])
        return salida


# ──────────────────────────────────────────────────────────────────────
# RECORRIDO CON HERENCIA DE CONTEXTO
# ──────────────────────────────────────────────────────────────────────

_RE_FILA  = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_RE_CELDA = re.compile(r"<t([hd])[^>]*>(.*?)</t\1>", re.S | re.I)


def parsear_tabla(tabla_html: str) -> list[list[str]]:
    """Tabla HTML -> lista de filas, cada fila lista de celdas ya en texto."""
    filas = []
    for fila_html in _RE_FILA.findall(tabla_html):
        celdas = [
            re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
            for _, c in _RE_CELDA.findall(fila_html)
        ]
        if any(celdas):
            filas.append(celdas)
    return filas


def extraer_de_tabla(filas: list[list[str]], soc_ctx, freq_ctx, pa_ctx,
                     vocab_soc: dict, detectar, ruta: list[str],
                     nivel: int) -> list[dict]:
    """
    Extracción respetando la estructura bidimensional de la tabla, que es
    exactamente lo que el árbol preserva y el texto plano ha perdido.

    En las tablas de la sección 4.8 la frecuencia suele estar en la cabecera de
    columna y el System Organ Class en la primera celda de cada fila. Aplanar la
    tabla destruye esa correspondencia: cada celda con una reacción hereda la
    frecuencia de SU columna y el SOC de SU fila.
    """
    if not filas:
        return []

    # Cabecera: columnas cuyo encabezado es una categoría de frecuencia.
    freq_columna: dict[int, str] = {}
    for j, celda in enumerate(filas[0]):
        f = detectar_frecuencia(celda)
        if f:
            freq_columna[j] = f
    cuerpo = filas[1:] if freq_columna else filas

    salida: list[dict] = []
    soc_fila = soc_ctx
    for fila in cuerpo:
        if not fila:
            continue
        soc_detectado = detectar_soc(fila[0], vocab_soc)
        freq_fila = detectar_frecuencia(fila[0])
        if soc_detectado:
            soc_fila = soc_detectado
        pa_fila = detectar_principio_activo(fila[0], pactivos_actuales) or pa_ctx

        for j, celda in enumerate(fila):
            # La primera celda es encabezado de fila cuando designa SOC o
            # frecuencia: no contiene reacciones que extraer.
            if j == 0 and (soc_detectado or freq_fila):
                continue
            frecuencia = freq_columna.get(j) or freq_fila or freq_ctx
            for m in detectar(celda):
                salida.append(_registro(m, soc_fila, frecuencia, pa_fila,
                                        ruta, nivel, "seccion"))
    return salida


# `extraer_de_tabla` necesita los principios activos del medicamento en curso;
# se fija antes de cada recorrido para no arrastrarlos por toda la firma.
pactivos_actuales: dict = {}


def extraer_de_arbol(arbol: dict, pactivos: dict, vocab_soc: dict,
                     detectar) -> list[dict]:
    """
    Condición C / C': la herencia usa la jerarquía real. Cada nodo conoce el
    SOC, la frecuencia y el principio activo de sus antepasados.
    """
    global pactivos_actuales
    pactivos_actuales = pactivos or {}
    salida: list[dict] = []

    def _walk(nodo: dict, soc: str | None, freq: str | None,
              pa: str | None, ruta: list[str], nivel: int):
        if not isinstance(nodo, dict):
            return
        for titulo, datos in nodo.items():
            if not isinstance(datos, dict):
                continue
            t = str(titulo or "").strip()
            soc_n = detectar_soc(t, vocab_soc) or soc
            freq_n = detectar_frecuencia(t) or freq
            pa_n = detectar_principio_activo(t, pactivos) or pa
            ruta_n = ruta + ([t] if t else [])

            # Tablas: se procesan como tablas, preservando fila y columna.
            for tabla in datos.get("tablas_html") or datos.get("tablas") or []:
                salida.extend(extraer_de_tabla(
                    parsear_tabla(tabla), soc_n, freq_n, pa_n,
                    vocab_soc, detectar, ruta_n, nivel,
                ))

            bloques = []
            md = datos.get("markdown") or datos.get("contenido_markdown") or ""
            if md:
                bloques.append(md)

            for bloque in bloques:
                for linea in bloque.splitlines():
                    linea = linea.strip()
                    if not linea:
                        continue
                    # una línea puede ser a su vez un encabezado local
                    soc_l = detectar_soc(linea, vocab_soc) or soc_n
                    freq_l = detectar_frecuencia(linea) or freq_n
                    pa_l = detectar_principio_activo(linea, pactivos) or pa_n
                    for m in detectar(linea):
                        salida.append(_registro(m, soc_l, freq_l, pa_l,
                                                ruta_n, nivel, "seccion"))

            hijos = datos.get("subsecciones") or datos.get("subsecction") or {}
            if hijos:
                _walk(hijos, soc_n, freq_n, pa_n, ruta_n, nivel + 1)

    _walk(arbol, None, None, None, [], 1)
    return salida


def extraer_de_texto(texto: str, pactivos: dict, vocab_soc: dict,
                     detectar) -> list[dict]:
    """
    Condición B: no hay jerarquía. Lo único disponible es la heurística ingenua
    de arrastrar el último encabezado visto en orden de lectura.
    """
    salida: list[dict] = []
    soc = freq = pa = None
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        soc = detectar_soc(linea, vocab_soc) or soc
        freq = detectar_frecuencia(linea) or freq
        pa = detectar_principio_activo(linea, pactivos) or pa
        for m in detectar(linea):
            salida.append(_registro(m, soc, freq, pa, [], 0, "texto"))
    return salida


def _registro(mencion: str, soc: str | None, freq: str | None, pa: str | None,
              ruta: list[str], nivel: int, fuente: str) -> dict:
    return {
        "reaccion": mencion,
        "sistema": soc or "No especificado",
        "sistema_fuente": "texto" if soc else "desconocido",
        "principio_activo": pa or "NO_ESPECIFICADO",
        "pa_fuente": fuente if pa else "no_especificado",
        "frecuencia": freq or "No especificada",
        "frecuencia_fuente": "texto" if freq else "no_especificada",
        "seccion_origen": " > ".join(ruta),
        "nivel_seccion": nivel,
    }


def deduplicar(reacciones: list[dict]) -> list[dict]:
    """Mismo criterio que aplica el pipeline generativo aguas abajo."""
    vistos, out = set(), []
    for r in reacciones:
        clave = (norm(r["reaccion"]), norm(r["sistema"]),
                 norm(r["frecuencia"]), norm(r["principio_activo"]))
        if clave not in vistos:
            vistos.add(clave)
            out.append(r)
    return out


# ──────────────────────────────────────────────────────────────────────
# EJECUCIÓN
# ──────────────────────────────────────────────────────────────────────

def ejecutar(extractor: str, condicion: str, gazetteer: Path | None,
             modelo_ner: str, modelo_emb: str, umbral_ner: float) -> None:

    if condicion not in ("B", "Cp", "C"):
        raise SystemExit(
            "Los baselines no generativos sólo tienen sentido en B, Cp y C: "
            "la condición A es HTML crudo y su tratamiento sería idéntico a B "
            "tras quitar las etiquetas."
        )

    ruta_repr = config.DIR_REPR / f"{condicion}.json"
    if not ruta_repr.exists():
        raise SystemExit(f"No existe {ruta_repr}. Ejecuta antes representaciones.py")
    with open(ruta_repr, encoding="utf-8") as f:
        repr_data = json.load(f)
    repr_data.pop("_meta", None)

    vocab_soc = cargar_vocabulario_soc()
    print(f"Vocabulario SOC: {len(vocab_soc)} claves.")

    # Vocabulario de reacciones, fijo o por fármaco según el baseline.
    vocab_fijo: set[str] | None = None
    if extractor == "lexico-gazetteer":
        if gazetteer is None:
            raise SystemExit("Indica --gazetteer /ruta/al/fichero")
        vocab_fijo = cargar_gazetteer(gazetteer)
    elif extractor == "bsc-zeroshot":
        vocab_fijo = cargar_gazetteer(gazetteer) if gazetteer else set()

    detector_ner = None
    if extractor == "bsc-zeroshot":
        detector_ner = DetectorNER(modelo_ner, modelo_emb, vocab_fijo or set(),
                                   umbral_ner)

    nombre = f"{extractor}__{condicion}"
    resultados: list[dict] = []
    telemetria: dict[str, dict] = {}

    for i, (cod, info) in enumerate(repr_data.items(), 1):
        t0 = time.time()
        pactivos = info.get("pactivos", {}) or {}

        if extractor == "lexico-inducido":
            vocab = lexico_inducido(cod)          # deja fuera este fármaco
        else:
            vocab = vocab_fijo or set()

        if detector_ner is not None:
            detectar = detector_ner
        else:
            detectar = lambda txt, _v=vocab: menciones_por_vocabulario(txt, _v)

        if condicion == "B":
            reacciones = extraer_de_texto(info["payload"], pactivos,
                                          vocab_soc, detectar)
        else:
            reacciones = extraer_de_arbol(info["payload"], pactivos,
                                          vocab_soc, detectar)
        reacciones = deduplicar(reacciones)

        resultados.append({
            "id_medicamento": cod,
            "pactivos": pactivos,
            "comercializado": info.get("comercializado"),
            "reacciones": reacciones,
        })
        telemetria[cod] = {
            "estrategia": "baseline",
            "json_valido": True,
            "truncado": False,
            "n_reacciones": len(reacciones),
            "n_chars_entrada": info["n_chars"],
            "tamano_vocabulario": len(vocab),
            "latencia_s": round(time.time() - t0, 2),
            "coste_estimado_usd": 0.0,
        }
        print(f"[{i}/{len(repr_data)}] {cod}: {len(reacciones)} reacciones "
              f"| vocab={len(vocab):,} | {telemetria[cod]['latencia_s']}s", flush=True)

    ruta_pred = config.DIR_PRED / f"{nombre}.json"
    with open(ruta_pred, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=1)
    with open(config.DIR_PRED / f"{nombre}.telemetria.json", "w", encoding="utf-8") as f:
        json.dump({"_meta": {"celda": nombre, "extractor": extractor,
                             "condicion": condicion, "estrategia": "baseline",
                             "gazetteer": str(gazetteer) if gazetteer else None,
                             "modelo_ner": modelo_ner if detector_ner else None,
                             **config.resumen()},
                   "por_medicamento": telemetria}, f, ensure_ascii=False, indent=1)

    total = sum(t["n_reacciones"] for t in telemetria.values())
    print(f"\nCelda {nombre}: {total} reacciones en {len(resultados)} fármacos")
    print(f"  {ruta_pred}")


def main() -> None:
    p = argparse.ArgumentParser(description="Baselines no generativos (B4)")
    p.add_argument("--extractor", required=True, choices=list(EXTRACTORES_BASELINE))
    p.add_argument("--condicion", required=True, choices=["B", "Cp", "C"])
    p.add_argument("--gazetteer", type=Path,
                   help="Fichero de vocabulario (SympTEMIST .tsv, MedDRA .asc, o .txt)")
    p.add_argument("--modelo-ner", default=MODELO_NER_POR_DEFECTO)
    p.add_argument("--modelo-emb", default=MODELO_EMB_POR_DEFECTO)
    p.add_argument("--umbral-ner", type=float, default=0.80,
                   help="Similitud mínima para enlazar una mención al vocabulario")
    a = p.parse_args()
    ejecutar(a.extractor, a.condicion, a.gazetteer, a.modelo_ner,
             a.modelo_emb, a.umbral_ner)


if __name__ == "__main__":
    main()
