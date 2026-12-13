"""
Regenera las extracciones de FarmaTox para todo el corpus CIMA con el mismo
extractor que se evaluó en la ablación (condición C: árbol discursivo +
principios activos canonicalizados), servido por vLLM.

NO toca Neo4j. Solo escribe ficheros JSON.

Se ejecuta DESDE la carpeta ablacion_B1_B4, porque reutiliza sus módulos
(config, ejecutar_celda y vendor/farmatox_extractor), de modo que el prompt
y el posprocesado son exactamente los evaluados.

Deduplicación: muchos genéricos comparten literalmente la sección 4.8. Cada
combinación distinta de (árbol, principios activos, nº de activos) se procesa
una sola vez y el resultado se asigna a todos los nregistro que la comparten.

Salida (en --salida):
  resultados/<hash>.json        reacciones extraídas + telemetría de ese árbol
  crudas/<hash>.txt             respuesta en bruto del modelo
  mapa_nregistro_hash.json      nregistro -> hash (para expandir después)
  sin_arbol.txt                 nregistros con arbol_contenido vacío
  errores.jsonl                 árboles que fallaron (p. ej. demasiado largos)
  resumen.json                  recuentos al terminar

Uso (en el servidor con GPU, con el modelo servido por vLLM; ver emet/README_EMET.md):
  python regenerar_grafo_70b.py --arboles RUTA/secciones_con_consenso_OK.json \
      --salida RUTA/salida_70b --limite 20 --paralelo 8      # prueba
  python regenerar_grafo_70b.py --arboles ... --salida ... --paralelo 8   # completo

Se puede parar y relanzar: los árboles ya hechos se saltan.
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ALIAS = "llama-3.3-70b-fp8"

# El código de la ablación debe estar en el directorio actual.
sys.path.insert(0, os.getcwd())
os.environ.setdefault("OPENAI_API_KEY", "no-usada-con-vllm")

import config  # noqa: E402
import ejecutar_celda as ec  # noqa: E402
from vendor import farmatox_extractor as fx  # noqa: E402


def clave_arbol(v: dict) -> str:
    base = {
        "arbol": v.get("arbol_contenido") or {},
        "pactivos": v.get("pactivos") or {},
        "num_activos": v.get("num_activos", 0),
    }
    s = json.dumps(base, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def preparar_cliente():
    # Replica lo que hace ejecutar() si aplica el bloque de vocabulario al prompt.
    if "aplicar_vocabulario" in inspect.getsource(ec.ejecutar):
        ec.aplicar_vocabulario()
        print("Bloque de vocabulario añadido al SYSTEM_PROMPT (como en la ablación).")
    cli = ec.crear_cliente(ALIAS)
    # vLLM puede estar servido con otro nombre (--served-model-name). Se usa el que
    # anuncie el servidor, que es el mismo punto de control.
    servidos = [m.id for m in cli.cli.models.list().data]
    if cli.modelo_id not in servidos:
        print(f"El servidor anuncia {servidos}; se usa '{servidos[0]}' en lugar de '{cli.modelo_id}'.")
        cli.modelo_id = servidos[0]
    huella = hashlib.md5(ec.prompt_sistema().encode("utf-8")).hexdigest()[:12]
    print(f"Modelo: {cli.modelo_id} | URL: {cli.url} | max_tokens: {config.max_tokens_de(ALIAS)} "
          f"| temperatura: {config.TEMPERATURA} | huella SYSTEM_PROMPT: {huella}")
    return cli, huella


def procesar(cli, h: str, nreg: str, v: dict, salida: Path, huella: str) -> dict:
    info = {
        "pactivos": v.get("pactivos") or {},
        "comercializado": v.get("comercializado"),
        "num_activos": v.get("num_activos", 0),
        "payload": v.get("arbol_contenido") or {},
    }
    user = ec.build_prompt_arbol(info, nreg)
    raw, tel = cli(user)
    (salida / "crudas" / f"{h}.txt").write_text(raw, encoding="utf-8")
    reacciones = fx.parsear_respuesta(ec.normalizar_respuesta(raw))
    reacciones = ec.completar_pa(reacciones, info)
    registro = {
        "hash": h,
        "nregistro_usado_en_prompt": nreg,
        "modelo": cli.modelo_id,
        "alias": ALIAS,
        "huella_system_prompt": huella,
        "fecha": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "telemetria": tel,
        "n_reacciones": len(reacciones),
        "reacciones": reacciones,
    }
    tmp = salida / "resultados" / f"{h}.json.tmp"
    tmp.write_text(json.dumps(registro, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.rename(salida / "resultados" / f"{h}.json")
    return registro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arboles", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--paralelo", type=int, default=8)
    ap.add_argument("--limite", type=int, default=0, help="procesar solo N árboles (prueba)")
    ap.add_argument("--incluir-no-comercializados", action="store_true")
    args = ap.parse_args()

    salida = Path(args.salida)
    for sub in ("resultados", "crudas"):
        (salida / sub).mkdir(parents=True, exist_ok=True)

    print("Leyendo árboles...", flush=True)
    d = json.load(open(args.arboles, encoding="utf-8"))

    sin_arbol, grupos = [], {}
    for nreg, v in d.items():
        if not v.get("arbol_contenido"):
            sin_arbol.append(nreg)
            continue
        if not args.incluir_no_comercializados and not v.get("comercializado"):
            continue
        grupos.setdefault(clave_arbol(v), []).append(nreg)

    (salida / "sin_arbol.txt").write_text("\n".join(sin_arbol), encoding="utf-8")
    mapa = {n: h for h, ns in grupos.items() for n in ns}
    (salida / "mapa_nregistro_hash.json").write_text(json.dumps(mapa), encoding="utf-8")

    # Cortos primero: llenan mejor la caché y dan resultados antes.
    def tam(h):
        return len(json.dumps(d[grupos[h][0]]["arbol_contenido"], ensure_ascii=False))
    pendientes = [h for h in sorted(grupos, key=tam)
                  if not (salida / "resultados" / f"{h}.json").exists()]
    if args.limite:
        pendientes = pendientes[: args.limite]

    print(f"Fichas con árbol en el filtro: {len(mapa)} | árboles distintos: {len(grupos)} | "
          f"sin árbol: {len(sin_arbol)} | pendientes ahora: {len(pendientes)}", flush=True)

    cli, huella = preparar_cliente()
    lock = threading.Lock()
    hechos, tok_out, t0 = 0, 0, time.time()

    def tarea(h):
        nreg = grupos[h][0]
        return procesar(cli, h, nreg, d[nreg], salida, huella)

    with ThreadPoolExecutor(max_workers=args.paralelo) as ex:
        futs = {ex.submit(tarea, h): h for h in pendientes}
        for f in as_completed(futs):
            h = futs[f]
            try:
                r = f.result()
                with lock:
                    hechos += 1
                    tok_out += r["telemetria"].get("tokens_salida", 0)
                    el = time.time() - t0
                    vel = tok_out / el if el else 0
                    falta = (len(pendientes) - hechos) * (el / hechos) / 3600
                    print(f"[{hechos}/{len(pendientes)}] {h[:8]} reacciones={r['n_reacciones']} "
                          f"trunc={r['telemetria'].get('truncado')} | {vel:.0f} tok/s | "
                          f"faltan ~{falta:.1f} h", flush=True)
            except Exception as e:  # noqa: BLE001
                with open(salida / "errores.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"hash": h, "nregistro": grupos[h][0],
                                         "error": repr(e)[:500]}, ensure_ascii=False) + "\n")
                print(f"ERROR {h[:8]}: {repr(e)[:200]}", flush=True)

    hechos_total = len(list((salida / "resultados").glob("*.json")))
    resumen = {
        "fichas_total": len(d),
        "fichas_sin_arbol": len(sin_arbol),
        "fichas_en_filtro": len(mapa),
        "arboles_distintos": len(grupos),
        "arboles_procesados": hechos_total,
        "solo_comercializados": not args.incluir_no_comercializados,
        "modelo": cli.modelo_id,
        "huella_system_prompt": huella,
    }
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
