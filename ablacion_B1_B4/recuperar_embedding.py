#!/usr/bin/env python3
"""Repara la cache de embeddings de OpenAI del evaluador de la ablacion.

Contexto: el 21-nov-2026 a las 20:09 _guardar_cache() se corto a mitad del
volcado y dejo embeddings_cache_openai.json con el JSON roto. El prefijo que
sobrevivio tiene 1.905 entradas completas; en memoria habia ~2.287, de modo que
se perdieron 381 terminos. Estan listados en claves_perdidas.json.

Que hace:
  1. Carga embeddings_cache_openai.recuperado.json (1.905 entradas intactas).
  2. Recalcula EN LOTES los terminos de claves_perdidas.json que falten.
  3. Escribe embeddings_cache_openai.json de forma ATOMICA
     (temporal + fsync + reparse + os.replace), que es lo que faltaba y
     lo que provoco el destrozo.

Es idempotente y relanzable: si se corta, lo ya calculado queda guardado y la
siguiente ejecucion sigue por donde iba.

Uso, desde ablacion_B1_B4/ con la clave en ../.env o en el entorno:
    python recuperar_embedding.py
    python recuperar_embedding.py --solo-reparar   # sin llamadas a la API
"""
import argparse, json, os, sys, tempfile
from pathlib import Path

BASE        = Path(__file__).resolve().parent
RECUPERADO  = BASE / "embeddings_cache_openai.recuperado.json"
VIVO        = BASE / "embeddings_cache_openai.json"
PERDIDAS    = BASE / "claves_perdidas.json"
MODELO      = "text-embedding-3-small"
DIM         = 1536
LOTE        = 100


def escribir_atomico(cache: dict) -> None:
    """Lo que _guardar_cache() deberia hacer y no hace."""
    fd, tmp = tempfile.mkstemp(dir=str(BASE), suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        json.loads(Path(tmp).read_text(encoding="utf-8"))   # no publicar basura
        os.replace(tmp, VIVO)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-reparar", action="store_true",
                    help="reinstala el JSON valido sin llamar a la API")
    args = ap.parse_args()

    if not RECUPERADO.exists():
        sys.exit(f"No encuentro {RECUPERADO.name}")
    cache = json.loads(RECUPERADO.read_text(encoding="utf-8"))
    print(f"Cargadas {len(cache)} entradas del fichero recuperado.")

    faltan = []
    if not args.solo_reparar:
        if not PERDIDAS.exists():
            sys.exit(f"No encuentro {PERDIDAS.name}")
        claves = json.loads(PERDIDAS.read_text(encoding="utf-8"))
        faltan = [k for k in claves if k not in cache]
        print(f"Listadas {len(claves)} claves perdidas; faltan por calcular {len(faltan)}.")

    if faltan:
        try:
            from dotenv import load_dotenv
            load_dotenv(BASE.parent / ".env")
        except ImportError:
            pass
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY no esta en el entorno ni en ../.env")
        from openai import OpenAI
        client = OpenAI()
        hechas = 0
        for i in range(0, len(faltan), LOTE):
            trozo = faltan[i:i + LOTE]
            resp = client.embeddings.create(model=MODELO, input=trozo)
            assert len(resp.data) == len(trozo), "la API devolvio otro numero de vectores"
            for item, k in zip(sorted(resp.data, key=lambda d: d.index), trozo):
                v = item.embedding
                assert len(v) == DIM, f"dimension inesperada {len(v)} en {k!r}"
                cache[k] = v
            hechas += len(trozo)
            escribir_atomico(cache)          # guardar cada lote: relanzable
            print(f"  {hechas}/{len(faltan)} calculadas y guardadas")
    else:
        escribir_atomico(cache)

    malas = [k for k, v in cache.items() if not isinstance(v, list) or len(v) != DIM]
    if malas:
        sys.exit(f"ATENCION: {len(malas)} entradas con dimension incorrecta, p.ej. {malas[:3]}")
    print(f"Escrito {VIVO.name} con {len(cache)} entradas (atomico, verificado).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
