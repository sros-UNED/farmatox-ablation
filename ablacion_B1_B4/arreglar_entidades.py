#!/usr/bin/env python3
"""Arregla las entidades HTML sin desescapar en la condicion A.

En la condicion A el modelo recibe HTML crudo y copia entidades (&#243;) a su
salida. _normalizar_texto() borra el & # y ; pero conserva los digitos, de modo
que 'V&#243;mitos' acaba en 'v 243 mitos' y no casa nunca con 'vomitos'.
Afecta a 2 celdas de 25: mistral-nemo-12b__A (201/1078 = 18,6%) y
llama-3.1-8b__A (18/1815 = 1,0%). Las otras 23 tienen cero.

Hace copia de seguridad, parchea y comprueba. NO reevalua.
"""
import re, shutil, sys, datetime, importlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
EVAL = BASE / "vendor" / "farmatox_evaluador.py"
sello = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

src = EVAL.read_text(encoding="utf-8")
if "html.unescape" in src:
    sys.exit("Ya esta parcheado.")

bak = EVAL.with_suffix(".py.bak_" + sello)
shutil.copy2(EVAL, bak)
print("Copia de seguridad:", bak.name)

if not re.search(r"^import html$", src, re.M):
    src = src.replace("import json\n", "import html\nimport json\n", 1)
    print("Anadido import html.")

VIEJO = ('    t = t.strip().lower()\n'
         '    t = unicodedata.normalize("NFD", t)')
NUEVO = ('    t = html.unescape(t)   # entidades de la condicion A: &#243; -> o\n'
         '    t = t.strip().lower()\n'
         '    t = unicodedata.normalize("NFD", t)')
if src.count(VIEJO) != 1:
    sys.exit("No encuentro el bloque (%d coincidencias). Nada modificado." % src.count(VIEJO))
src = src.replace(VIEJO, NUEVO)
EVAL.write_text(src, encoding="utf-8")
print("Parche aplicado en _normalizar_texto.")

sys.path.insert(0, str(BASE))
import vendor.farmatox_evaluador as fe
importlib.reload(fe)
for crudo, esperado in [("V&#243;mitos", "vomitos"), ("N&#225;useas", "nauseas"), ("Cefalea", "cefalea")]:
    got = fe._normalizar_texto(crudo)
    ok = "OK" if got == esperado else ("FALLO, esperaba " + repr(esperado))
    print("  %-18r -> %-14r %s" % (crudo, got, ok))
    if got != esperado:
        shutil.copy2(bak, EVAL)
        sys.exit("Revertido desde la copia de seguridad.")

print("")
print("Hecho. Reevalua SOLO las dos celdas afectadas:")
print("    python evaluar_celda.py --celda mistral-nemo-12b__A")
print("    python evaluar_celda.py --celda llama-3.1-8b__A")
print("    python agregar_matriz.py")
print("    python JBI/generar_tablas.py && python JBI/generar_figuras.py")
