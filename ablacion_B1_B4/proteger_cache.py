#!/usr/bin/env python3
"""Hace atomica la escritura de la cache de embeddings.

_guardar_cache() abre el fichero VIVO en modo "w", que lo vacia al instante, y
vuelca 72 MB encima. Si el proceso muere a mitad, la cache queda destruida: es
lo que paso el 21-nov-2026 y lo que volveria a pasar con las 24 evaluaciones
del barrido de umbrales. Aqui se sustituye por temporal + fsync + reparse de
verificacion + os.replace, que en POSIX es atomico.
"""
import datetime, shutil, sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent / "vendor" / "farmatox_evaluador.py"
src = EVAL.read_text(encoding="utf-8")

if "os.replace(tmp" in src:
    sys.exit("Ya esta parcheado: _guardar_cache escribe de forma atomica.")

VIEJO = ('def _guardar_cache() -> None:\n'
         '    with open(_active_cache_path, "w", encoding="utf-8") as f:\n'
         '        json.dump(_emb_cache, f, ensure_ascii=False)')
NUEVO = ('def _guardar_cache() -> None:\n'
         '    # Escritura atomica: si el proceso muere a mitad, el fichero vivo\n'
         '    # sigue intacto porque solo se sustituye al final y de una pieza.\n'
         '    import os, tempfile\n'
         '    destino = Path(_active_cache_path)\n'
         '    fd, tmp = tempfile.mkstemp(dir=str(destino.parent), suffix=".json.tmp")\n'
         '    try:\n'
         '        with os.fdopen(fd, "w", encoding="utf-8") as f:\n'
         '            json.dump(_emb_cache, f, ensure_ascii=False)\n'
         '            f.flush()\n'
         '            os.fsync(f.fileno())\n'
         '        with open(tmp, "r", encoding="utf-8") as f:\n'
         '            json.load(f)          # no publicar un JSON roto\n'
         '        os.replace(tmp, destino)\n'
         '    except BaseException:\n'
         '        Path(tmp).unlink(missing_ok=True)\n'
         '        raise')

if src.count(VIEJO) != 1:
    sys.exit("No encuentro _guardar_cache tal cual (%d coincidencias). Nada modificado." % src.count(VIEJO))

bak = EVAL.with_suffix(".py.bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
shutil.copy2(EVAL, bak)
print("Copia de seguridad:", bak.name)
EVAL.write_text(src.replace(VIEJO, NUEVO), encoding="utf-8")
print("Parche aplicado: _guardar_cache ahora escribe de forma atomica.")

import ast
ast.parse(EVAL.read_text(encoding="utf-8"))
print("Sintaxis del modulo verificada.")
