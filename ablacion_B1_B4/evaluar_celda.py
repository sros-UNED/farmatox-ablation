"""
evaluar_celda.py — evalúa una celda de la matriz con el matcher FIJADO
======================================================================

Envuelve el evaluador original (`vendor/farmatox_evaluador.py`, celda 3 del
notebook `pipeline/6_evaluacion.ipynb`) sin modificarlo.

Por qué hace falta una envoltura
--------------------------------
En el evaluador original, `son_equivalentes()` recibe el umbral como valor por
defecto del argumento:

    def son_equivalentes(t1, t2, client, umbral: float = SIM_THRESHOLD)

ese valor por defecto queda ligado EN TIEMPO DE DEFINICIÓN al SIM_THRESHOLD del
módulo, y las tres llamadas que existen (líneas 683, 696 y 701) nunca pasan
`umbral`. Consecuencia: el `--umbral` del entry point original, que reasigna
`SIM_THRESHOLD` después del import, **no tiene ningún efecto**. La única forma
de fijar el umbral es exportar la variable de entorno SIM_THRESHOLD antes de
importar el módulo, que es lo que se hace aquí.

Cada celda se evalúa dos veces:

    semantico  umbral = config.MATCHER_UMBRAL (0.72 por defecto)
    exacto     umbral = 1.01  → ningún par se acepta por embeddings, de modo que
               sólo cuentan las coincidencias exactas tras normalización.
               Es la cota inferior que el artículo debe reportar al lado.

Uso
---
    python evaluar_celda.py --celda gpt-4o__C
    python evaluar_celda.py --todas
    python evaluar_celda.py --celda gpt-4o__C --modo exacto
    python evaluar_celda.py --celda gpt-4o__C --umbral 0.85     # para la curva de B5

Salida
------
    evaluaciones/<celda>__<modo>.json   (+ .xlsx)
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402

sys.path.insert(0, str(config.RAIZ))
sys.path.insert(0, str(config.BASE))


def cargar_evaluador(umbral: float, backend: str, modelo: str):
    """
    Importa (o reimporta) el evaluador con el umbral ya fijado en el entorno,
    para que quede ligado al valor por defecto de son_equivalentes().
    """
    os.environ["SIM_THRESHOLD"]        = str(umbral)
    os.environ["EMBEDDING_BACKEND"]    = backend
    os.environ["LOCAL_EMBEDDING_MODEL"] = modelo

    if "vendor.farmatox_evaluador" in sys.modules:
        del sys.modules["vendor.farmatox_evaluador"]
    ev = importlib.import_module("vendor.farmatox_evaluador")

    # Comprobación explícita: el umbral tiene que haber quedado ligado.
    ligado = ev.son_equivalentes.__defaults__[-1]
    if abs(ligado - umbral) > 1e-9:
        raise SystemExit(
            f"El umbral no quedó ligado (esperado {umbral}, ligado {ligado}). "
            "Revisa el orden de los imports."
        )

    _parchear_cadenas_vacias(ev, ligado)
    if backend == "local":
        _parchear_dispositivo(ev)
    if config.FREQ_ALIAS_ACTIVO:
        ev.FREQ_NORM_MAP.update(config.FREQ_ALIAS)
        print(f"  alias de frecuencia activo: {config.FREQ_ALIAS}")
    return ev


def _parchear_dispositivo(ev) -> None:
    """
    `vendor/_init_local_model` fija device="cuda", que es lo que había en el
    notebook original. En el portátil no hay CUDA: hay Metal (mps) o, en el
    peor caso, la CPU. Se sustituye la función por una que elige el mejor
    dispositivo disponible. El modelo es pequeño (~550 MB) y los términos a
    embeber son menos de dos mil, así que en CPU tampoco duele.

    No se modifica `vendor/`, que sigue siendo copia literal del notebook.
    """
    def _init_local_model(model_name: str) -> None:
        if ev._local_st_model is not None:
            return
        from sentence_transformers import SentenceTransformer
        import torch
        if torch.cuda.is_available():
            dispositivo = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dispositivo = "mps"
        else:
            dispositivo = "cpu"
        print(f"  emparejador local: '{model_name}' en {dispositivo}")
        ev._local_st_model = SentenceTransformer(model_name, device=dispositivo)

    ev._init_local_model = _init_local_model


def _sufijo_emparejador(backend: str, modelo: str) -> str:
    """
    Distingue en el nombre del fichero las evaluaciones hechas con un
    emparejador distinto del publicado. Sin esto, reevaluar con otro modelo
    de embeddings sobrescribe las evaluaciones de OpenAI y se pierde la
    comparación, que es justamente lo que se quiere medir.
    """
    if backend == "openai" and modelo == "text-embedding-3-small":
        return ""
    corto = modelo.split("/")[-1].replace("_", "-")
    return f"__{corto}"


def _parchear_cadenas_vacias(ev, umbral_ligado: float) -> None:
    """
    El backend de embeddings de OpenAI rechaza la cadena vacía con un 400
    ('input cannot be an empty string'); el backend local la toleraba, así que
    esto no se veía en las corridas originales. Una sola fila del ground truth
    tiene el SOC vacío, y las predicciones pueden traer campos vacíos también.

    Se envuelve `son_equivalentes` para que la comparación se resuelva sin
    llamar a la API cuando uno de los dos términos está vacío: dos vacíos son
    equivalentes, uno vacío frente a uno con contenido no lo es. No se modifica
    `vendor/`, que sigue siendo copia literal del notebook.
    """
    original = ev.son_equivalentes
    normalizar = ev._normalizar_texto

    def son_equivalentes(t1, t2, client, umbral: float = umbral_ligado):
        n1, n2 = normalizar(t1 or ""), normalizar(t2 or "")
        if n1 == n2:
            return True, 1.0
        if not n1 or not n2:
            return False, 0.0
        return original(t1, t2, client, umbral)

    ev.son_equivalentes = son_equivalentes


def evaluar_celda(celda: str, modo: str, umbral: float | None = None,
                  modelo: str | None = None) -> Path:
    ruta_pred = config.DIR_PRED / f"{celda}.json"
    if not ruta_pred.exists():
        raise SystemExit(f"No existe {ruta_pred}. Ejecuta antes ejecutar_celda.py")

    if umbral is None:
        umbral = (config.MATCHER_UMBRAL_EXACTO if modo == "exacto"
                  else config.MATCHER_UMBRAL)
    modelo = modelo or config.MATCHER_MODELO

    # Con el backend de OpenAI, la clave se comprueba ANTES de empezar si está
    # definida. Sin clave se evalúa solo con la caché de embeddings que acompaña
    # al repositorio; si falta algún término, el evaluador lo dice y se para.
    if config.MATCHER_BACKEND == "openai":
        if os.getenv("OPENAI_API_KEY"):
            config.comprobar_clave_openai()
        else:
            print("Sin OPENAI_API_KEY: se evalúa solo con la caché de embeddings.")

    ev = cargar_evaluador(umbral, config.MATCHER_BACKEND, modelo)

    etiqueta = modo if umbral in (config.MATCHER_UMBRAL, config.MATCHER_UMBRAL_EXACTO) \
        else f"u{umbral:.2f}"
    # OJO: nada de with_suffix() aquí. El alias del modelo lleva un punto
    # ('llama-3.1-8b'), así que Path lo toma por extensión y
    # Path('llama-3.1-8b__C__semantico').with_suffix('.json') devuelve
    # 'llama-3.json', machacando las cuatro condiciones en un solo fichero.
    base = f"{celda}__{etiqueta}{_sufijo_emparejador(config.MATCHER_BACKEND, modelo)}"
    ruta_json = config.DIR_EVAL / f"{base}.json"
    ruta_xlsx = config.DIR_EVAL / f"{base}.xlsx"

    print(f"Evaluando {celda} | modo={etiqueta} | umbral={umbral} | "
          f"backend={config.MATCHER_BACKEND} | modelo={modelo}")

    ev.evaluar(
        ruta_excel=str(config.GROUND_TRUTH_XLSX),
        ruta_json_pred=str(ruta_pred),
        ruta_salida_json=str(ruta_json),
        ruta_salida_xlsx=str(ruta_xlsx),
        backend=config.MATCHER_BACKEND,
        local_model=modelo,
    )

    # Anota la procedencia dentro del propio fichero de métricas.
    with open(ruta_json, encoding="utf-8") as f:
        datos = json.load(f)
    datos["_meta_ablacion"] = {
        "celda": celda, "modo": etiqueta, "umbral": umbral,
        "matcher_backend": config.MATCHER_BACKEND, "matcher_modelo": modelo,
        **config.resumen(),
    }
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=1)

    print(f"  -> {ruta_json}")
    return ruta_json


def celdas_disponibles() -> list[str]:
    return sorted(
        p.stem for p in config.DIR_PRED.glob("*.json")
        if not p.name.endswith(".telemetria.json")
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evalúa celdas con el matcher fijado")
    p.add_argument("--celda", help="p. ej. gpt-4o__C  (ver --listar)")
    p.add_argument("--todas", action="store_true",
                   help="Evalúa todas las celdas presentes, en modo semántico y exacto")
    p.add_argument("--modo", default="semantico", choices=["semantico", "exacto"])
    p.add_argument("--umbral", type=float,
                   help="Umbral explícito (para la curva F1 vs umbral de B5)")
    p.add_argument("--modelo", help="Modelo de embeddings alternativo (robustez de B5)")
    p.add_argument("--listar", action="store_true")
    a = p.parse_args()

    if a.listar:
        for c in celdas_disponibles():
            print(c)
        return

    if a.todas:
        for c in celdas_disponibles():
            for modo in ("semantico", "exacto"):
                evaluar_celda(c, modo, modelo=a.modelo)
    elif a.celda:
        evaluar_celda(a.celda, a.modo, a.umbral, a.modelo)
    else:
        p.error("Indica --celda X, --todas o --listar")


if __name__ == "__main__":
    main()
