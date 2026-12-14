#!/usr/bin/env python
"""
descargar_datos.py — descarga de Zenodo los datos del corpus de FarmaTox y los
deja donde los esperan los notebooks y los scripts.

    python descargar_datos.py                     # todo salvo el gold standard
    python descargar_datos.py --solo snapshot     # solo una parte (se puede repetir)
    python descargar_datos.py --destino /ruta     # otra carpeta de datos

Registro: https://doi.org/10.5281/zenodo.25165131 (versión 2.0; el DOI de todas
las versiones es 10.5281/zenodo.22256894).

Conjuntos (--solo):

    snapshot   cima_snapshot_2026-04.parquet -> resultado_medicamento_preprocesado_parquet
               Snapshot de CIMA de abril de 2026 (26.708 fichas). Entrada del
               notebook 3, que lo busca con ese nombre exacto, sin extensión.
    secciones  secciones_con_consenso_OK.json.gz -> secciones_con_consenso_OK.json
               Andamiaje de la sección 4.8 de cada ficha. Entrada del notebook 5,
               de ablacion_B1_B4/representaciones.py y de regenerar_grafo_70b.py.
    70b        llama33_70b_resultados.tar.gz -> salida_70b/
               Tripletas extraídas con Llama 3.3 70B de los medicamentos
               comercializados.
    grafo      farmatox_grafo_tripletas.csv.gz -> farmatox_grafo_tripletas.csv
               Tripletas de la primera versión del grafo de FarmaTox.
    gold       ground_truth_meddra_limpio.xlsx
               El gold standard. Ya está en la raíz del repositorio (es el mismo
               fichero), así que solo se descarga si se pide.

La carpeta de datos es la de los notebooks y la ablación: FARMATOX_OUTPUTS (en el
.env de la raíz o en el entorno) o, si no está definida, salidas_pipeline/ en la
raíz del repositorio. Cada fichero se comprueba con su MD5 antes de colocarlo, y
lo que ya está en su sitio no se vuelve a descargar (salvo con --forzar).

Solo usa la biblioteca estándar de Python.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
REGISTRO = "25165131"
# FARMATOX_ZENODO_URL solo sirve para probar el script contra una copia local de los ficheros
URL_BASE = os.getenv("FARMATOX_ZENODO_URL", f"https://zenodo.org/records/{REGISTRO}/files")

# nombre en Zenodo, MD5, qué se hace con él, nombre final en la carpeta de datos
CONJUNTOS = {
    "snapshot": ("cima_snapshot_2026-04.parquet", "587f47ea37ba2707fd1f33a9c3e91673",
                 "copiar", "resultado_medicamento_preprocesado_parquet"),
    "secciones": ("secciones_con_consenso_OK.json.gz", "17a7f922afe9bef2dad7f34ceac5468f",
                  "gunzip", "secciones_con_consenso_OK.json"),
    "70b": ("llama33_70b_resultados.tar.gz", "49bba12d82c92fa7b37fe268d741f795",
            "untar", "salida_70b"),
    "grafo": ("farmatox_grafo_tripletas.csv.gz", "190256a08c6867d8ed3ef9846e799d84",
              "gunzip", "farmatox_grafo_tripletas.csv"),
    "gold": ("ground_truth_meddra_limpio.xlsx", "11267c3a71b28403b2ea0b097d744142",
             "copiar", "ground_truth_meddra_limpio.xlsx"),
}
POR_DEFECTO = ["snapshot", "secciones", "70b", "grafo"]


def carpeta_de_datos(destino: str | None) -> Path:
    """La misma regla que pipeline/rutas.py y ablacion_B1_B4/config.py."""
    if destino:
        return Path(destino).expanduser()
    env = Path(os.getenv("FARMATOX_ENV", REPO / ".env"))
    if "FARMATOX_OUTPUTS" not in os.environ and env.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env, override=False)
        except ImportError:  # sin python-dotenv: se lee la línea a mano
            for linea in env.read_text(encoding="utf-8").splitlines():
                clave, _, valor = linea.partition("=")
                if clave.strip() == "FARMATOX_OUTPUTS" and valor.strip():
                    os.environ["FARMATOX_OUTPUTS"] = valor.strip().strip("'\"")
    return Path(os.getenv("FARMATOX_OUTPUTS", REPO / "salidas_pipeline")).expanduser()


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar(nombre: str, destino: Path) -> None:
    url = f"{URL_BASE}/{nombre}?download=1"
    print(f"  descargando {url}")
    peticion = urllib.request.Request(url, headers={"User-Agent": "farmatox-descargar-datos"})
    with urllib.request.urlopen(peticion) as r, open(destino, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        hecho = 0
        while True:
            bloque = r.read(1 << 20)
            if not bloque:
                break
            f.write(bloque)
            hecho += len(bloque)
            if total:
                print(f"\r    {hecho / 1e6:7.1f} de {total / 1e6:.1f} MB", end="", flush=True)
    print()


def extraer_tar(tar_gz: Path, carpeta: Path) -> None:
    with tarfile.open(tar_gz, "r:gz") as tar:
        base = carpeta.resolve()
        for miembro in tar.getmembers():
            final = (carpeta / miembro.name).resolve()
            if not (miembro.isfile() or miembro.isdir()) or base not in (final, *final.parents):
                sys.exit(f"ERROR: entrada inesperada en {tar_gz.name}: {miembro.name}")
        try:
            tar.extractall(carpeta, filter="data")
        except TypeError:  # Python sin el parámetro filter; las entradas ya se han comprobado
            tar.extractall(carpeta)


def preparar(clave: str, datos: Path, forzar: bool) -> bool:
    nombre, md5_esperado, accion, final = CONJUNTOS[clave]
    ruta_final = datos / final
    print(f"\n[{clave}] {nombre}")
    if ruta_final.exists() and not forzar:
        if accion == "copiar" and md5(ruta_final) != md5_esperado:
            print(f"  AVISO: {ruta_final} existe pero su MD5 no coincide; usa --forzar para sustituirlo")
            return False
        print(f"  ya está: {ruta_final}")
        return True

    parcial = datos / (nombre + ".part")
    try:
        descargar(nombre, parcial)
    except Exception as e:  # sin red, registro aún no publicado, etc.
        parcial.unlink(missing_ok=True)
        print(f"  ERROR al descargar: {e}")
        return False
    obtenido = md5(parcial)
    if obtenido != md5_esperado:
        parcial.unlink(missing_ok=True)
        print(f"  ERROR: MD5 {obtenido}, se esperaba {md5_esperado}. Fichero descartado.")
        return False

    if accion == "copiar":
        parcial.replace(ruta_final)
    elif accion == "gunzip":
        temporal = ruta_final.with_name(ruta_final.name + ".tmp")
        with gzip.open(parcial, "rb") as entrada, open(temporal, "wb") as salida:
            shutil.copyfileobj(entrada, salida, 1 << 20)
        temporal.replace(ruta_final)
        parcial.unlink()
    elif accion == "untar":
        extraer_tar(parcial, datos)  # sobrescribe los ficheros del paquete; no borra nada más
        parcial.unlink()
    print(f"  listo: {ruta_final}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", action="append", choices=list(CONJUNTOS),
                    help="descargar solo este conjunto (se puede repetir)")
    ap.add_argument("--destino", help="carpeta de datos (por defecto FARMATOX_OUTPUTS o salidas_pipeline/)")
    ap.add_argument("--forzar", action="store_true", help="volver a descargar aunque ya esté")
    args = ap.parse_args()

    datos = carpeta_de_datos(args.destino)
    datos.mkdir(parents=True, exist_ok=True)
    claves = args.solo or POR_DEFECTO
    print(f"Registro de Zenodo: {REGISTRO}  |  carpeta de datos: {datos}")

    fallos = [c for c in claves if not preparar(c, datos, args.forzar)]
    if fallos:
        sys.exit(f"\nNo se completó: {', '.join(fallos)}")
    print("\nTodo en su sitio.")


if __name__ == "__main__":
    main()
