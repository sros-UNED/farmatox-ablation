"""
representaciones.py — materializa las cuatro representaciones de entrada del
eje 1 de la matriz (A, B, C', C) para los medicamentos del ground truth.
=========================================================================

    A   HTML de la sección 4.8, leído del snapshot del pipeline (columna `HTML`
        de `medicamentos.pkl`). Ninguna estructura explícita: el modelo tiene
        que inferirla del markup presentacional. Es la condición de control.

    B   Texto plano, leído del mismo snapshot (columna `MARK`) y despojado de
        las marcas de Markdown — encabezados, énfasis y viñetas. Sin jerarquía
        ni información de nivel. Aísla el efecto de la estructura respecto a A,
        que además arrastra el ruido del HTML.

    IMPORTANTE — A y B salen del MISMO snapshot que produjo los árboles de C.
    Descargar el HTML de CIMA hoy compararía la ficha técnica actual contra un
    árbol construido en abril de 2026, y la diferencia entre condiciones
    quedaría confundida con el cambio del documento. La descarga desde la API
    sigue disponible con `--fuente cima`, pero sólo como respaldo y avisando.

    C'  Árbol jerárquico completo, pero con los principios activos SIN
        canonicalizar: sólo la denominación española tal como aparece en el
        registro de CIMA, sin el nombre canónico RxNorm en inglés. Aísla el
        efecto del consenso tripartito.

    C   Árbol jerárquico + principios activos canonicalizados. Es el sistema
        publicado.

Uso
---
    python representaciones.py --todas
    python representaciones.py --condicion A --forzar-descarga

Salida
------
    representaciones/<COND>.json

    {
      "_meta": {...},
      "<id_medicamento>": {
          "pactivos": {...},
          "comercializado": bool,
          "num_activos": int,
          "payload": <str | dict>,     # lo que se le entrega al extractor
          "n_chars": int
      },
      ...
    }

Nota sobre A: requiere red hacia la API de CIMA. El HTML descargado se cachea
en `cache_html_cima/<id>.html`, de modo que sólo se descarga una vez.
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

# El directorio del script tiene que estar en sys.path aunque se invoque desde
# otro cwd o con PYTHONSAFEPATH activado.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402

sys.path.insert(0, str(config.BASE))


# ──────────────────────────────────────────────────────────────────────
# CARGA DE ENTRADAS
# ──────────────────────────────────────────────────────────────────────

def codigos_ground_truth() -> list[str]:
    """Códigos de medicamento presentes en el Excel de ground truth."""
    df = pd.read_excel(config.GROUND_TRUTH_XLSX, dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    col = "CODIGO" if "CODIGO" in df.columns else df.columns[0]
    codigos = [str(c).strip().removesuffix(".0") for c in df[col].dropna().unique()]
    return sorted(set(codigos))


def cargar_fichas() -> dict[str, dict]:
    """Árbol de contenido por medicamento (salida del notebook 4)."""
    if not config.FICHAS_JSON.exists():
        raise SystemExit(
            f"No encuentro {config.FICHAS_JSON}.\n"
            "Es la salida del notebook 4 (secciones_con_consenso_OK.json).\n"
            "Indica su ruta con la variable de entorno FICHAS_JSON."
        )
    with open(config.FICHAS_JSON, encoding="utf-8") as f:
        datos = json.load(f)
    if isinstance(datos, list):                     # por si viene como lista
        datos = {str(r.get("id_medicamento") or r.get("codigo")): r for r in datos}
    return {str(k).strip(): v for k, v in datos.items()}


# ──────────────────────────────────────────────────────────────────────
# SNAPSHOT DEL PIPELINE — fuente por defecto de A y B
# ──────────────────────────────────────────────────────────────────────

def cargar_snapshot() -> dict:
    ruta = config.DIR_REPR / "snapshot_gt.json"
    if not ruta.exists():
        raise SystemExit(
            f"No existe {ruta}. Ejecuta primero:\n"
            "    python preparar_snapshot.py"
        )
    with open(ruta, encoding="utf-8") as f:
        snap = json.load(f)
    snap.pop("_meta", None)
    return snap


_MD_MARCAS = [
    (re.compile(r"^#{1,6}\s*", re.M), ""),        # encabezados
    (re.compile(r"^[\-\*\+]\s+", re.M), ""),      # viñetas
    (re.compile(r"^\d+\.\s+", re.M), ""),         # listas numeradas
    (re.compile(r"\*{1,3}([^*]+)\*{1,3}"), r"\1"),  # énfasis / negrita
    (re.compile(r"_{1,3}([^_]+)_{1,3}"), r"\1"),
    (re.compile(r"^\s*\|"), ""),                  # bordes de tabla
    (re.compile(r"^[\s\-\|:]+$", re.M), ""),      # separadores de tabla
]


def markdown_a_texto_plano(mark: str) -> str:
    """
    Quita del Markdown toda marca que señale estructura. Lo que queda es el
    contenido en orden de lectura, que es exactamente lo que recibe un sistema
    sin andamiaje.
    """
    t = mark
    for patron, rep in _MD_MARCAS:
        t = patron.sub(rep, t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return "\n".join(l.strip() for l in t.splitlines() if l.strip())


# ──────────────────────────────────────────────────────────────────────
# COMPROBACIÓN DE DERIVA — ¿es el snapshot el mismo texto que el árbol?
# ──────────────────────────────────────────────────────────────────────

_PALABRA_RE = re.compile(r"[a-z0-9]{4,}")

# Entidades y artefactos del markup que NO son palabras del documento y que, si
# no se filtran, producen un desajuste sistemático entre el texto del HTML y el
# del árbol (el árbol ya viene con las entidades decodificadas).
_RUIDO_MARKUP = {
    "nbsp", "amp", "quot", "apos", "lt", "gt", "aacute", "eacute", "iacute",
    "oacute", "uacute", "ntilde", "uuml", "ordm", "ordf", "middot", "hellip",
    "mdash", "ndash", "rsquo", "lsquo", "ldquo", "rdquo", "times", "deg",
    "span", "style", "font", "family", "size", "margin", "line", "height",
    "width", "border", "align", "valign", "colspan", "rowspan", "class",
    "table", "tbody", "thead", "text", "color", "solid", "left", "right",
    "center", "padding", "bottom", "collapse", "normal", "roman", "times",
}


def _bolsa(texto: str) -> set[str]:
    """
    Bolsa de tipos de palabra comparable entre representaciones: se decodifican
    las entidades HTML, se quitan los diacríticos y se descartan los tokens que
    provienen del markup y no del documento.
    """
    t = html_mod.unescape(texto or "")
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return {w for w in _PALABRA_RE.findall(t) if w not in _RUIDO_MARKUP}


def comprobar_deriva(codigos: list[str], fichas: dict, snapshot: dict) -> pd.DataFrame:
    """
    Comprueba dos cosas distintas sobre el mismo fármaco:

    1. DERIVA — ¿el HTML del snapshot y el árbol vienen del mismo documento?
       Se mide con `cobertura_arbol_en_html`: qué fracción del vocabulario del
       árbol aparece en el HTML. Si baja, el árbol contiene material que el
       HTML no tiene, y la comparación A frente a C'/C no es válida.

    2. PARIDAD DE CONTENIDO B vs C — ¿el texto plano de la condición B contiene
       lo mismo que el árbol de la condición C? Se mide con
       `cobertura_arbol_en_mark`. Esto importa porque el árbol guarda las tablas
       aparte (`tablas_html`) y el Markdown podría no incluirlas: si la
       cobertura baja, la comparación B frente a C confundiría «sin jerarquía»
       con «sin tablas», que son dos cosas distintas.
    """
    filas = []
    for cod in codigos:
        info = fichas.get(cod)
        snap = snapshot.get(cod)
        if not info or not snap:
            continue

        b_arbol = _bolsa(" ".join(arbol_a_texto_plano(info.get("arbol_contenido", {}) or {})))
        b_html = _bolsa(_TAG_RE.sub(" ", snap.get("html", "")))
        b_mark = _bolsa(markdown_a_texto_plano(snap.get("mark", "")))

        def cob(a: set, b: set) -> float | None:
            return round(len(a & b) / len(a), 3) if a else None

        filas.append({
            "codigo": cod,
            "palabras_arbol": len(b_arbol),
            "palabras_html": len(b_html),
            "palabras_mark": len(b_mark),
            "cobertura_arbol_en_html": cob(b_arbol, b_html),
            "cobertura_html_en_arbol": cob(b_html, b_arbol),
            "cobertura_arbol_en_mark": cob(b_arbol, b_mark),
            "solo_en_arbol": len(b_arbol - b_html),
            "solo_en_html": len(b_html - b_arbol),
        })
    return pd.DataFrame(filas)


# ──────────────────────────────────────────────────────────────────────
# CONDICIÓN A — respaldo: descarga desde la API de CIMA
# ──────────────────────────────────────────────────────────────────────

def _buscar_html_en_respuesta(obj) -> str:
    """
    La API de CIMA devuelve el contenido de la sección en un campo cuyo nombre
    ha variado entre versiones ('contenido', 'texto', 'html'). Se busca de forma
    defensiva la cadena más larga que contenga markup.
    """
    candidatos: list[str] = []

    def _walk(o):
        if isinstance(o, dict):
            for v in o.values():
                _walk(v)
        elif isinstance(o, list):
            for v in o:
                _walk(v)
        elif isinstance(o, str) and "<" in o and ">" in o:
            candidatos.append(o)

    _walk(obj)
    return max(candidatos, key=len) if candidatos else ""


def html_seccion_48(codigo: str, forzar: bool = False) -> str:
    """HTML de la sección 4.8, con caché en disco."""
    cache = config.DIR_CACHE_HTML / f"{codigo}.html"
    if cache.exists() and not forzar:
        return cache.read_text(encoding="utf-8")

    from cima.cima_api import MyCimaAPI

    api = MyCimaAPI()
    texto, code = api.get_info_medicamento_section(
        typeDoc=1, nregister=codigo, section="4.8"
    )
    if code != 200 or texto is None:
        print(f"  [WARN] {codigo}: CIMA devolvió {code}", file=sys.stderr)
        return ""
    contenido = _buscar_html_en_respuesta(texto)
    cache.write_text(contenido, encoding="utf-8")
    time.sleep(0.3)                                  # cortesía con la API
    return contenido


# ──────────────────────────────────────────────────────────────────────
# CONDICIÓN B — texto plano linealizado
# ──────────────────────────────────────────────────────────────────────

_TAG_RE = re.compile(r"<[^>]+>")


def _tabla_html_a_lineas(tabla_html: str) -> list[str]:
    """
    Aplana una tabla HTML a líneas de texto separadas por tabuladores,
    sin conservar la estructura bidimensional como tal. Es deliberado: la
    condición B tiene que perder la estructura, no preservarla en otro formato.
    """
    filas = re.findall(r"<tr[^>]*>(.*?)</tr>", tabla_html, re.S | re.I)
    lineas = []
    for fila in filas:
        celdas = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", fila, re.S | re.I)
        textos = [html_mod.unescape(_TAG_RE.sub(" ", c)).strip() for c in celdas]
        textos = [re.sub(r"\s+", " ", t) for t in textos if t]
        if textos:
            lineas.append("\t".join(textos))
    return lineas


def arbol_a_texto_plano(nodo: dict) -> list[str]:
    """
    Recorre el árbol en orden de lectura y devuelve líneas de texto plano.
    Los títulos de sección se emiten como líneas normales, sin marcas y sin
    nivel: eso es precisamente lo que se le quita al modelo en esta condición.
    """
    lineas: list[str] = []

    def _walk(n: dict):
        if not isinstance(n, dict):
            return
        for titulo, datos in n.items():
            if not isinstance(datos, dict):
                continue
            if titulo:
                lineas.append(str(titulo).strip())
            md = datos.get("markdown") or datos.get("contenido_markdown") or ""
            if md:
                limpio = re.sub(r"^#{1,6}\s*", "", md, flags=re.M)   # quita jerarquía markdown
                limpio = re.sub(r"^[\-\*\+]\s*", "", limpio, flags=re.M)
                lineas.extend(
                    l.strip() for l in limpio.splitlines() if l.strip()
                )
            for tabla in datos.get("tablas_html") or datos.get("tablas") or []:
                lineas.extend(_tabla_html_a_lineas(tabla))
            hijos = datos.get("subsecciones") or datos.get("subsecction") or {}
            if hijos:
                _walk(hijos)

    _walk(nodo)
    return lineas


# ──────────────────────────────────────────────────────────────────────
# CONDICIONES C' y C — árbol jerárquico
# ──────────────────────────────────────────────────────────────────────

def pactivos_sin_canonicalizar(pactivos: dict) -> dict:
    """
    C' : se conserva la denominación de CIMA y se elimina el canónico RxNorm.
    El diccionario original es {NOMBRE_ES: nombre_canonico_en}; aquí el valor
    pasa a ser None, que es como el pipeline representa "no canonicalizado".
    """
    return {k: None for k in (pactivos or {})}


# ──────────────────────────────────────────────────────────────────────
# CONSTRUCCIÓN
# ──────────────────────────────────────────────────────────────────────

def construir(condicion: str, fuente: str = "snapshot",
              forzar_descarga: bool = False) -> Path:
    if condicion not in config.CONDICIONES:
        raise SystemExit(f"Condición desconocida: {condicion}. Opciones: {config.CONDICIONES}")

    fichas = cargar_fichas()
    codigos = codigos_ground_truth()
    snapshot = cargar_snapshot() if fuente == "snapshot" else {}
    if fuente == "cima" and condicion == "A":
        print("[AVISO] --fuente cima descarga el HTML de hoy. El árbol de C se "
              "construyó con un snapshot anterior, así que la comparación A vs C "
              "puede quedar confundida con cambios de la ficha técnica.",
              file=sys.stderr)
    faltan = [c for c in codigos if c not in fichas]
    if faltan:
        print(f"[WARN] {len(faltan)} códigos del GT no están en FICHAS_JSON: {faltan}",
              file=sys.stderr)

    salida: dict = {
        "_meta": {
            "condicion": condicion,
            "n_medicamentos": 0,
            "fichas_json": config.ruta_publica(config.FICHAS_JSON),
            "ground_truth": config.ruta_publica(config.GROUND_TRUTH_XLSX),
            **config.resumen(),
        }
    }

    for cod in codigos:
        info = fichas.get(cod)
        if info is None:
            continue
        pactivos = info.get("pactivos", {}) or {}
        arbol = info.get("arbol_contenido", {}) or {}

        snap = snapshot.get(cod, {})

        if condicion == "A":
            if fuente == "snapshot":
                payload = snap.get("html", "")
            else:
                payload = html_seccion_48(cod, forzar=forzar_descarga)
            pa_out = pactivos_sin_canonicalizar(pactivos)
        elif condicion == "B":
            if fuente == "snapshot" and snap.get("mark"):
                payload = markdown_a_texto_plano(snap["mark"])
            else:
                # Respaldo: linealizar el árbol quitando toda marca de estructura.
                payload = "\n".join(arbol_a_texto_plano(arbol))
            pa_out = pactivos_sin_canonicalizar(pactivos)
        elif condicion == "Cp":
            payload = arbol
            pa_out = pactivos_sin_canonicalizar(pactivos)
        else:                                          # C
            payload = arbol
            pa_out = pactivos

        salida[cod] = {
            "pactivos": pa_out,
            "comercializado": info.get("comercializado"),
            "num_activos": info.get("num_activos", len(pactivos)),
            "payload": payload,
            "n_chars": len(payload if isinstance(payload, str)
                           else json.dumps(payload, ensure_ascii=False)),
        }

    salida["_meta"]["n_medicamentos"] = len(salida) - 1
    salida["_meta"]["fuente"] = fuente
    ruta = config.DIR_REPR / f"{condicion}.json"
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=1)

    tam = [v["n_chars"] for k, v in salida.items() if k != "_meta"]
    vacios = sum(1 for t in tam if t == 0)
    print(f"{condicion}: {len(tam)} medicamentos | chars mediana={int(pd.Series(tam).median())} "
          f"max={max(tam) if tam else 0} | vacíos={vacios} -> {ruta}")
    return ruta


def main() -> None:
    p = argparse.ArgumentParser(description="Materializa las representaciones A/B/C'/C")
    p.add_argument("--condicion", choices=list(config.CONDICIONES))
    p.add_argument("--todas", action="store_true")
    p.add_argument("--fuente", default="snapshot", choices=["snapshot", "cima"],
                   help="Origen de A y B: 'snapshot' (medicamentos.pkl, recomendado) "
                        "o 'cima' (descarga en vivo, sólo como respaldo)")
    p.add_argument("--forzar-descarga", action="store_true",
                   help="Con --fuente cima, ignora la caché de HTML")
    p.add_argument("--comprobar-deriva", action="store_true",
                   help="Compara el vocabulario del snapshot con el del árbol y sale")
    a = p.parse_args()

    if a.comprobar_deriva:
        df = comprobar_deriva(codigos_ground_truth(), cargar_fichas(), cargar_snapshot())
        ruta = config.DIR_REPR / "deriva_snapshot_vs_arbol.csv"
        df.to_csv(ruta, index=False)
        print(df.to_string(index=False))
        print(f"\n1) DERIVA  árbol ⊂ HTML : mediana={df.cobertura_arbol_en_html.median():.3f} "
              f"mínimo={df.cobertura_arbol_en_html.min():.3f}")
        print(f"   (recíproca HTML ⊂ árbol: mediana={df.cobertura_html_en_arbol.median():.3f})")
        print(f"2) PARIDAD árbol ⊂ MARK : mediana={df.cobertura_arbol_en_mark.median():.3f} "
              f"mínimo={df.cobertura_arbol_en_mark.min():.3f}")
        print(f"-> {ruta}")
        print("\nLectura: 'árbol ⊂ HTML' bajo en un fármaco = el árbol y el HTML no "
              "vienen del mismo documento, y ese fármaco no sirve para comparar A "
              "contra C'/C.\n'árbol ⊂ MARK' bajo = el texto plano de la condición B "
              "pierde contenido que el árbol sí tiene (típicamente las tablas), y "
              "entonces B vs C mezclaría 'sin jerarquía' con 'sin tablas'.")
        return

    if a.todas:
        for c in config.CONDICIONES:
            construir(c, a.fuente, a.forzar_descarga)
    elif a.condicion:
        construir(a.condicion, a.fuente, a.forzar_descarga)
    else:
        p.error("Indica --condicion X, --todas o --comprobar-deriva")


if __name__ == "__main__":
    main()
