"""
ejecutar_celda.py — ejecuta UNA celda de la matriz (extractor x condición)
=========================================================================

Reutiliza el código original sin reimplementarlo: importa
`vendor/farmatox_extractor.py`, que es la celda 7 del notebook
`pipeline/5_enriqueciendo_json_final.ipynb` extraída literalmente. El SYSTEM_PROMPT y el esquema
de salida son por tanto byte a byte los mismos en todas las condiciones; lo
único que cambia entre A/B y C'/C es el mensaje de usuario, porque en A y B no
hay árbol que describir.

Instrumentación añadida respecto al pipeline original (necesaria para el
artículo y hoy inexistente):

    json_valido      la respuesta parseó a un array JSON
    truncado         la respuesta se cortó (finish_reason == "length" en OpenAI,
                     o se alcanzó max_new_tokens en Llama). Es la hipótesis a
                     contrastar sobre la caída de recall en documentos largos.
    n_reacciones     reacciones devueltas
    tokens_entrada / tokens_salida / latencia_s / coste_estimado_usd

Uso
---
    python ejecutar_celda.py --extractor gpt-4o    --condicion C
    python ejecutar_celda.py --extractor gpt-4o    --condicion C --estrategia sectional
    python ejecutar_celda.py --extractor llama-3-8b --condicion C
    python ejecutar_celda.py --extractor gpt-4o    --condicion A --solo 06960,39411

Salida
------
    predicciones/<extractor>__<condicion>[__<estrategia>].json   ← formato del evaluador
    predicciones/<...>.telemetria.json                            ← instrumentación
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import threading
import re
import traceback
import unicodedata
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402

sys.path.insert(0, str(config.RAIZ))
sys.path.insert(0, str(config.BASE))

from vendor import farmatox_extractor as fx           # noqa: E402

# Precios de referencia para estimar coste (USD / 1M tokens). Ajusta si cambian.
PRECIO_USD_1M = {"gpt-4o": {"in": 2.50, "out": 10.00}}


# ──────────────────────────────────────────────────────────────────────
# PROMPT PARA LAS CONDICIONES SIN ÁRBOL (A y B)
# ──────────────────────────────────────────────────────────────────────

_VOCABULARIO_APLICADO = False


def aplicar_vocabulario() -> None:
    """
    Añade la lista cerrada de clases de MedDRA al prompt de sistema cuando la
    cata está activa.

    Se parchea el ATRIBUTO DEL MÓDULO y no cada punto de llamada porque hay
    cuatro rutas —OpenAI, vLLM, transformers local y el recorrido sectional,
    que usa el valor por defecto de `fx.llamar_al_modelo`— y parchear solo
    algunas mediría la cata a medias. En la condición A el documento mayor
    (144.802 caracteres) supera MAX_CHARS_WHOLE y entra por sectional, así que
    esa ruta no es hipotética.

    Idempotente: aplicarla dos veces no duplica el bloque.
    """
    global _VOCABULARIO_APLICADO
    if _VOCABULARIO_APLICADO or not config.VOCABULARIO_SOC:
        return
    fx.SYSTEM_PROMPT = fx.SYSTEM_PROMPT + config.bloque_vocabulario()
    _VOCABULARIO_APLICADO = True
    print(f"  cata de vocabulario ACTIVA: {len(config.SOC_MEDDRA)} clases "
          f"añadidas al prompt de sistema")


def prompt_sistema() -> str:
    """El prompt de sistema vigente, ya con la cata aplicada si procede."""
    aplicar_vocabulario()
    return fx.SYSTEM_PROMPT


def build_prompt_plano(payload: str, info: dict, id_med: str, condicion: str) -> str:
    """
    Mensaje de usuario para A (HTML crudo) y B (texto plano).

    Deliberadamente NO describe ninguna estructura ni da instrucciones de
    recorrido jerárquico: la condición de control consiste precisamente en que
    el modelo tenga que inferir la organización del documento por sí mismo.
    Los metadatos del medicamento se mantienen porque también están presentes
    en C y C' — si se quitaran, la comparación mediría dos cosas a la vez.
    """
    pactivos = info.get("pactivos", {}) or {}
    pa_str = ", ".join(
        f"{es} ({en})" if en else str(es) for es, en in pactivos.items()
    ) or "no disponible"

    etiqueta = ("fragmento HTML de la sección 4.8 tal como lo publica CIMA"
                if condicion == "A"
                else "texto de la sección 4.8")

    return (
        "━━━ MEDICAMENTO ━━━\n"
        f"ID: {id_med}\n"
        f"Principios activos: {pa_str}\n"
        f"Comercializado: {info.get('comercializado')}\n"
        f"Número de principios activos: {info.get('num_activos', len(pactivos))}\n\n"
        f"━━━ CONTENIDO (sección 4.8) ━━━\n"
        f"A continuación se incluye el {etiqueta}.\n"
        "Extrae TODAS las reacciones adversas que encuentres.\n\n"
        f"{payload}\n"
    )


def build_prompt_arbol(info: dict, id_med: str) -> str:
    """Mensaje de usuario para C' y C: el del pipeline original, sin cambios."""
    info_med = {
        "pactivos": info.get("pactivos", {}) or {},
        "comercializado": info.get("comercializado"),
        "num_activos": info.get("num_activos", 0),
        "arbol_contenido": info.get("payload", {}),
    }
    return fx._build_prompt_whole(info_med, id_med)


# ──────────────────────────────────────────────────────────────────────
# LLAMADAS INSTRUMENTADAS
# ──────────────────────────────────────────────────────────────────────

class ClienteOpenAI:
    """
    Cliente para cualquier extremo que hable la API de OpenAI. Eso incluye a
    OpenAI y a un servidor vLLM local: el protocolo es el mismo, así que un
    modelo abierto servido en la propia máquina entra en la matriz sin código
    nuevo, solo cambiando la URL base.
    """

    def __init__(self, alias: str = "gpt-4o") -> None:
        self.nombre = alias
        self.url = config.SERVIDOR_POR_ALIAS.get(alias)
        self.modelo_id = (config.MODELOS_POR_ALIAS.get(alias)
                          if self.url else config.MODELO_OPENAI)
        from openai import OpenAI
        import os
        if self.url:
            # Un servidor local no pide credencial, pero el cliente exige que
            # el campo no esté vacío.
            self.cli = OpenAI(api_key=os.getenv("VLLM_API_KEY", "local"),
                              base_url=self.url,
                              timeout=config.TIMEOUT_HTTP_S, max_retries=2)
            print(f"Usando {self.modelo_id} servido en {self.url}", flush=True)
        else:
            fx.cargar_credenciales()
            clave = os.getenv("OPENAI_API_KEY")
            if not clave:
                raise SystemExit("Falta OPENAI_API_KEY en el .env")
            self.cli = OpenAI(api_key=clave, timeout=config.TIMEOUT_HTTP_S)

    def __call__(self, user_content: str) -> tuple[str, dict]:
        t0 = time.time()
        r = self.cli.chat.completions.create(
            model=self.modelo_id,
            messages=[
                {"role": "system", "content": prompt_sistema()},
                {"role": "user", "content": user_content},
            ],
            temperature=config.TEMPERATURA,
            max_tokens=config.max_tokens_de(self.nombre),
        )
        dt = time.time() - t0
        u = r.usage
        # Un modelo servido en la propia máquina no tiene precio por token.
        p = ({"in": 0, "out": 0} if self.url
             else PRECIO_USD_1M.get(self.modelo_id, {"in": 0, "out": 0}))
        return r.choices[0].message.content.strip(), {
            "finish_reason": r.choices[0].finish_reason,
            "truncado": r.choices[0].finish_reason == "length",
            "tokens_entrada": u.prompt_tokens,
            "tokens_salida": u.completion_tokens,
            "latencia_s": round(dt, 2),
            "coste_estimado_usd": round(
                u.prompt_tokens / 1e6 * p["in"] + u.completion_tokens / 1e6 * p["out"], 5
            ),
        }


class ClienteLlamaLocal:
    """Modelo abierto cargado en la GPU local. Generación greedy (do_sample
    False), para que la celda sea reproducible: con muestreo, dos corridas de
    la misma condición dan listas de reacciones distintas y la ablación deja de
    medir la representación."""

    def __init__(self, alias: str) -> None:
        self.nombre = alias
        self.modelo_id = config.MODELOS_POR_ALIAS[alias]
        self.contexto = config.CONTEXTO_POR_ALIAS[alias]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        print(f"Cargando {self.modelo_id} (contexto {self.contexto:,}) ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(self.modelo_id)
        # Los puntos de control ya cuantizados (FP8 del 70B, MXFP4 de gpt-oss)
        # quieren dtype="auto": forzar bfloat16 los descuantizaría y entonces
        # no cabrían. Lo que no está en CARGA_POR_ALIAS se carga en bfloat16.
        carga = dict(config.CARGA_POR_ALIAS.get(alias, {"dtype": torch.bfloat16}))
        if carga.pop("cuantizacion", None) == "nf4":
            from transformers import BitsAndBytesConfig
            carga["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            carga.setdefault("dtype", torch.bfloat16)
        try:                                    # transformers >= 4.56
            self.model = AutoModelForCausalLM.from_pretrained(
                self.modelo_id, device_map="auto", **carga)
        except TypeError:                       # versiones anteriores
            carga["torch_dtype"] = carga.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.modelo_id, device_map="auto", **carga)
        self.model.eval()
        print(f"Modelo listo en {self.model.device}.", flush=True)

    def __call__(self, user_content: str) -> tuple[str, dict]:
        # `apply_chat_template` devuelve un tensor en las versiones antiguas de
        # transformers y un BatchEncoding (un diccionario) en las recientes.
        # Pedirle `.shape` a un BatchEncoding lanza un AttributeError SIN
        # mensaje, que es justo el error más difícil de diagnosticar. Se cubren
        # los dos casos y se pasa la máscara de atención cuando la hay.
        mensajes = [{"role": "system", "content": prompt_sistema()},
                    {"role": "user", "content": user_content}]
        kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True)
        if config.es_razonador(self.nombre):
            # El esfuerzo de razonamiento viaja en la plantilla de chat en los
            # modelos que lo admiten; los que no, lo ignoran o lanzan TypeError.
            try:
                enc = self.tok.apply_chat_template(
                    mensajes, reasoning_effort=config.ESFUERZO_RAZONAMIENTO, **kw)
            except TypeError:
                enc = self.tok.apply_chat_template(mensajes, **kw)
        else:
            enc = self.tok.apply_chat_template(mensajes, **kw)
        if not hasattr(enc, "keys"):
            enc = {"input_ids": enc}
        entradas = {k: v.to(self.model.device) for k, v in dict(enc).items()
                    if k in ("input_ids", "attention_mask")}

        n_in = int(entradas["input_ids"].shape[-1])
        hueco = self.contexto - n_in
        if hueco <= 0:
            raise SystemExit(
                f"La entrada ({n_in:,} tokens) no cabe en el contexto de "
                f"{self.modelo_id} ({self.contexto:,}). Usa --extractor "
                f"llama-3.1-8b, que tiene 131.072.")
        presupuesto = config.max_tokens_de(self.nombre)
        max_nuevos = min(presupuesto, hueco)
        if max_nuevos < presupuesto:
            print(f"      aviso: salida limitada a {max_nuevos:,} tokens "
                  f"(entrada {n_in:,} de {self.contexto:,})", flush=True)

        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(
                **entradas,
                max_new_tokens=max_nuevos,
                do_sample=config.LLAMA_DO_SAMPLE,
                pad_token_id=self.tok.eos_token_id,
            )
        dt = time.time() - t0
        nuevos = out[0][n_in:]
        # skip_special_tokens=False: las marcas de canal de un razonador son
        # tokens especiales y sin ellas no hay forma de saber dónde acaba el
        # pensamiento y empieza la respuesta.
        crudo = self.tok.decode(nuevos, skip_special_tokens=False)
        texto, n_pensamiento = quitar_razonamiento(crudo, self.nombre)
        texto = texto.strip()
        return texto, {
            "chars_pensamiento": n_pensamiento,
            "finish_reason": "length" if len(nuevos) >= max_nuevos else "stop",
            "truncado": len(nuevos) >= max_nuevos,
            "tokens_entrada": n_in,
            "max_tokens_efectivo": max_nuevos,
            "tokens_salida": int(len(nuevos)),
            "latencia_s": round(dt, 2),
            "coste_estimado_usd": 0.0,
        }


@contextlib.contextmanager
def sectional_instrumentado(cliente):
    """
    `fx.extraer_sectional` llama a `fx.llamar_al_modelo`, que solo sabe hablar
    con los SDK originales (OpenAI, Anthropic, Gemini, o un par modelo/tokenizer
    para Llama). Aquí se sustituye temporalmente por nuestro cliente
    instrumentado. Dos razones:

      1. Hace que la ruta SECTIONAL funcione con cualquier extractor, incluido
         `llama-3-8b`, sin tocar `vendor/`.
      2. Devuelve tokens, coste y truncamiento por llamada, que en la ruta
         original se perdían (la telemetría los dejaba en None).

    Se parchea el atributo del módulo, no el fichero: `vendor/` sigue intacto.
    """
    # El parcheo es de un atributo de módulo, así que no es seguro entre
    # hilos: con varias peticiones en vuelo, dos documentos sectional se
    # pisarían el cliente. El cerrojo serializa SOLO esta ruta; la ruta whole,
    # que es la que se usa siempre en este corpus, sigue yendo en paralelo.
    _CERROJO_SECTIONAL.acquire()
    original = fx.llamar_al_modelo
    medidas: list[dict] = []

    def _llamar(_cli, _prov, user_content, system_prompt=None):
        raw, m = cliente(user_content)
        medidas.append(m)
        return raw

    fx.llamar_al_modelo = _llamar
    try:
        yield medidas
    finally:
        fx.llamar_al_modelo = original
        _CERROJO_SECTIONAL.release()


def agregar_medidas(medidas: list[dict], estrategia: str) -> dict:
    """Suma la telemetría de las llamadas de un recorrido por secciones."""
    return {
        "estrategia": estrategia,
        "n_llamadas": len(medidas),
        "tokens_entrada": sum(m["tokens_entrada"] for m in medidas),
        "tokens_salida": sum(m["tokens_salida"] for m in medidas),
        "coste_estimado_usd": round(sum(m["coste_estimado_usd"] for m in medidas), 5),
        "truncado": any(m["truncado"] for m in medidas),
        "json_valido": True,
    }


def crear_cliente(extractor: str):
    if extractor == "gpt-4o" or config.es_servido(extractor):
        return ClienteOpenAI(extractor)
    if extractor == "llama-3.3-70b":
        raise SystemExit(
            "El alias 'llama-3.3-70b' ya no existe porque la cuantización\n"
            "forma parte de la identidad del modelo. Elige:\n"
            "  --extractor llama-3.3-70b-fp8   (servido con vLLM, FP8 nativo)\n"
            "  --extractor llama-3.3-70b-nf4   (transformers + bitsandbytes, 4 bits)\n"
            "Ver emet/README_EMET.md.")
    if extractor in config.MODELOS_POR_ALIAS:
        return ClienteLlamaLocal(extractor)
    raise SystemExit(f"Extractor desconocido: {extractor}. Opciones: {config.EXTRACTORES}")


# ──────────────────────────────────────────────────────────────────────
# POSPROCESADO — idéntico al del pipeline original
# ──────────────────────────────────────────────────────────────────────

def quitar_razonamiento(texto: str, alias: str) -> tuple[str, int]:
    """
    Separa la respuesta del bloque de razonamiento y devuelve también cuántos
    caracteres ocupaba este, para poder medir el impuesto.

    Hace falta tratarlo aparte de `normalizar_respuesta`: la cadena de
    razonamiento suele contener corchetes, así que recortar genéricamente hasta
    el primer "[" engancharía un fragmento del pensamiento en lugar del JSON.
    """
    marcas = config.MARCAS_FIN_RAZONAMIENTO.get(alias)
    if not marcas:
        return re.sub(r"<\|[^|]*\|>", "", texto), 0
    for marca in marcas:
        i = texto.rfind(marca)
        if i >= 0:
            respuesta = texto[i + len(marca):]
            return re.sub(r"<\|[^|]*\|>", "", respuesta), i + len(marca)
    # No apareció ninguna marca: o el modelo no razonó, o se cortó dentro del
    # razonamiento. Se devuelve todo y la telemetría lo marcará con 0.
    return re.sub(r"<\|[^|]*\|>", "", texto), 0


_CERROJO_SECTIONAL = threading.Lock()


def normalizar_respuesta(raw: str) -> str:
    """
    Quita el preámbulo en prosa antes del array JSON.

    Esto NO es cosmético. `vendor.parsear_respuesta` solo intenta recuperar un
    JSON truncado si el texto limpio **empieza** por "["; si el modelo escribe
    antes algo como "Here is the JSON:" o una valla de markdown con texto, esa
    rama no se activa y una respuesta de 16.000 tokens se descarta entera,
    devolviendo cero reacciones. `gpt-4o` empieza por "[" y nunca se topó con
    ello; un modelo de 8B sí.

    Se aplica igual a todos los modelos. Para una respuesta que ya empieza por
    "[" es la identidad, así que no altera las celdas de `gpt-4o`.
    """
    limpio = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    i = limpio.find("[")
    return limpio[i:] if i > 0 else limpio


def completar_pa(reacciones: list[dict], info: dict) -> list[dict]:
    """
    Si el medicamento tiene un solo principio activo y el modelo no lo asignó,
    se hereda. Es lo que hace `extraer_whole` en el pipeline original; se
    replica aquí para que A/B/C'/C se posprocesen igual.
    """
    pactivos = info.get("pactivos", {}) or {}
    if len(pactivos) != 1:
        return reacciones
    es, en = next(iter(pactivos.items()))
    unico = en or es
    for r in reacciones:
        if not r.get("principio_activo") or r["principio_activo"] in (
            "NO_ESPECIFICADO", "NOT_SPECIFIED", ""
        ):
            r["principio_activo"] = unico
            r["pa_fuente"] = "medicamento"
    return reacciones


# ──────────────────────────────────────────────────────────────────────
# EJECUCIÓN DE LA CELDA
# ──────────────────────────────────────────────────────────────────────

def ejecutar(extractor: str, condicion: str, estrategia: str,
             solo: list[str] | None, reanudar: bool,
             rehacer_vacios: bool = False, paralelo: int = 1) -> None:

    ruta_repr = config.DIR_REPR / f"{condicion}.json"
    if not ruta_repr.exists():
        raise SystemExit(
            f"No existe {ruta_repr}. Ejecuta primero:\n"
            f"    python representaciones.py --condicion {condicion}"
        )
    with open(ruta_repr, encoding="utf-8") as f:
        repr_data = json.load(f)
    meta_repr = repr_data.pop("_meta")

    if meta_repr.get("huella_config") != config.huella_config():
        print("[WARN] la representación se generó con otra huella de config "
              f"({meta_repr.get('huella_config')} vs {config.huella_config()}).",
              file=sys.stderr)

    sufijo = f"__{estrategia}" if estrategia != config.ESTRATEGIA_POR_DEFECTO else ""
    nombre = f"{extractor}__{condicion}{sufijo}{config.sufijo_celda()}"
    ruta_pred = config.DIR_PRED / f"{nombre}.json"
    ruta_tel  = config.DIR_PRED / f"{nombre}.telemetria.json"

    hechos: dict[str, dict] = {}
    telemetria: dict[str, dict] = {}
    if reanudar and ruta_pred.exists():
        for reg in json.load(open(ruta_pred, encoding="utf-8")):
            hechos[str(reg["id_medicamento"])] = reg
        if ruta_tel.exists():
            telemetria = json.load(open(ruta_tel, encoding="utf-8")).get("por_medicamento", {})
        if rehacer_vacios:
            vacios = [c for c, r in hechos.items() if not r.get("reacciones")]
            for c in vacios:
                hechos.pop(c); telemetria.pop(c, None)
            if vacios:
                print(f"Rehaciendo {len(vacios)} documentos que quedaron "
                      f"vacíos: {vacios}")
        print(f"Reanudando: {len(hechos)} medicamentos ya hechos.")

    codigos = [c for c in repr_data if (solo is None or c in solo)]
    pendientes = [c for c in codigos if c not in hechos]
    print(f"Celda {nombre}: {len(pendientes)} pendientes de {len(codigos)}.")
    if not pendientes:
        return

    cliente = crear_cliente(extractor)

    def procesar(cod: str) -> tuple[str, dict | None, dict]:
        """
        Procesa UN documento y devuelve (código, registro, telemetría).

        Se ejecuta en un hilo del grupo, así que no escribe nada en disco ni
        toca los diccionarios compartidos: solo devuelve su resultado. El
        guardado lo hace el hilo principal, que es el único escritor.
        """
        info = repr_data[cod]
        vacio = (isinstance(info["payload"], str) and not info["payload"].strip()) or \
                (isinstance(info["payload"], dict) and not info["payload"])
        if vacio:
            return cod, None, {"error": "payload_vacio"}

        usar_sectional = (
            condicion in ("Cp", "C")
            and (estrategia == "sectional"
                 or (estrategia == "auto" and info["n_chars"] > config.MAX_CHARS_WHOLE))
        )

        if usar_sectional:
            info_med = {
                "pactivos": info.get("pactivos", {}) or {},
                "comercializado": info.get("comercializado"),
                "num_activos": info.get("num_activos", 0),
                "arbol_contenido": info["payload"],
            }
            t0 = time.time()
            with sectional_instrumentado(cliente) as medidas:
                reacciones = fx.extraer_sectional(cod, info_med, cliente, extractor)
            tel = agregar_medidas(medidas, "sectional")
            tel["latencia_s"] = round(time.time() - t0, 2)
        else:
            if condicion in ("A", "B"):
                user = build_prompt_plano(info["payload"], info, cod, condicion)
            else:
                user = build_prompt_arbol(info, cod)
            raw, tel = cliente(user)
            tel["estrategia"] = "whole"
            try:
                reacciones = fx.parsear_respuesta(normalizar_respuesta(raw))
                tel["json_valido"] = isinstance(reacciones, list)
                tel["menciones_en_bruto"] = raw.count('"reaccion"')
            except Exception as e:
                reacciones = []
                tel["json_valido"] = False
                tel["error_parseo"] = str(e)[:200]
            tel["n_chars_respuesta"] = len(raw)
            if not reacciones:
                tel["vacio"] = True
                ruta_cruda = config.DIR_CRUDAS / f"{nombre}__{cod}.txt"
                ruta_cruda.write_text(raw, encoding="utf-8")
                tel["respuesta_cruda"] = ruta_cruda.name

        if config.FALLBACK_TRUNCADO and tel.get("truncado"):
            n_antes = len(reacciones)
            reacciones, tel_fb = reprocesar_partiendo(
                cod, info, condicion, extractor, cliente)
            tel.update(tel_fb)
            tel["n_reacciones_antes_fallback"] = n_antes

        reacciones = completar_pa(reacciones, info)
        tel["n_reacciones"] = len(reacciones)
        tel["n_chars_entrada"] = info["n_chars"]
        return cod, {
            "id_medicamento": cod,
            "pactivos": info.get("pactivos", {}) or {},
            "comercializado": info.get("comercializado"),
            "reacciones": reacciones,
        }, tel

    def guardar() -> None:
        with open(ruta_pred, "w", encoding="utf-8") as f:
            json.dump(list(hechos.values()), f, ensure_ascii=False, indent=1)
        with open(ruta_tel, "w", encoding="utf-8") as f:
            json.dump(
                {"_meta": {"celda": nombre, "extractor": extractor,
                           "condicion": condicion, "estrategia": estrategia,
                           "paralelo": paralelo, **config.resumen()},
                 "por_medicamento": telemetria},
                f, ensure_ascii=False, indent=1,
            )

    errores_mostrados: list[str] = []
    hecho = 0

    def anotar(cod: str, reg: dict | None, tel: dict, exc: Exception | None) -> None:
        nonlocal hecho
        hecho += 1
        marca = f"[{hecho}/{len(pendientes)}] {cod}:"
        if exc is not None:
            if not errores_mostrados:
                errores_mostrados.append(cod)
                print("\n--- traza del primer fallo "
                      "(los siguientes solo se resumen) ---", flush=True)
                traceback.print_exception(type(exc), exc, exc.__traceback__)
                print("--- fin de la traza ---\n", flush=True)
            print(f"{marca} ERROR {type(exc).__name__}: "
                  f"{exc or '(sin mensaje; ver la traza de arriba)'}",
                  file=sys.stderr, flush=True)
            telemetria[cod] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            return
        telemetria[cod] = tel
        if reg is None:
            print(f"{marca} payload vacío, se omite.", flush=True)
            return
        hechos[cod] = reg
        extras = []
        if tel.get("vacio"):
            extras.append(f"SIN REACCIONES -> {tel.get('respuesta_cruda')}")
        if "n_reacciones_antes_fallback" in tel:
            extras.append(f"fallback {tel['n_reacciones_antes_fallback']}"
                          f"->{tel['n_reacciones']}")
        print(f"{marca} {tel['n_reacciones']} reacciones | "
              f"trunc={tel.get('truncado')} | {tel.get('latencia_s')}s"
              + ("  | " + ", ".join(extras) if extras else ""), flush=True)

    if paralelo > 1:
        print(f"Enviando hasta {paralelo} documentos a la vez.", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=paralelo) as pool:
            futuros = {pool.submit(procesar, c): c for c in pendientes}
            for fut in concurrent.futures.as_completed(futuros):
                cod = futuros[fut]
                try:
                    anotar(*fut.result(), None)
                except Exception as e:
                    anotar(cod, None, {}, e)
                guardar()
    else:
        for cod in pendientes:
            try:
                anotar(*procesar(cod), None)
            except Exception as e:
                anotar(cod, None, {}, e)
            guardar()

    ok = [t for t in telemetria.values() if "error" not in t]
    trunc = sum(1 for t in ok if t.get("truncado"))
    inval = sum(1 for t in ok if t.get("json_valido") is False)
    coste = sum(t.get("coste_estimado_usd") or 0 for t in ok)
    print(f"\nCelda {nombre} terminada: {len(ok)} OK | truncados={trunc} | "
          f"JSON inválido={inval} | coste≈${coste:.2f}")
    print(f"  {ruta_pred}\n  {ruta_tel}")


# ──────────────────────────────────────────────────────────────────────
# REINTENTO DE LOS DOCUMENTOS TRUNCADOS
# ──────────────────────────────────────────────────────────────────────
# El pipeline original conmuta a la estrategia SECTIONAL cuando la ENTRADA
# supera los 120.000 caracteres. Pero la restricción que de verdad ata es la
# SALIDA: con max_tokens=16.000 la respuesta se corta en las fichas con muchas
# reacciones, independientemente de lo grande que sea el documento. De hecho el
# árbol más grande del corpus de evaluación (37.092 caracteres) NO se trunca,
# mientras que uno de 29.601 sí, porque tiene más reacciones que escribir.
#
# El disparador correcto es `finish_reason == "length"`: si la respuesta se
# cortó, hay que partir la entrada y volver a intentarlo. Eso es lo que hace
# esta función, y produce una celda nueva con sufijo `__retry` para que la
# comparación con la celda original sea explícita.

def _clave_norm(valor) -> str:
    """Minúsculas, sin tildes y sin puntuación, para que 'Cefalea.' y 'cefalea'
    no cuenten como dos reacciones distintas al unir trozos."""
    s = unicodedata.normalize("NFKD", str(valor or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def _deduplicar(reacciones: list[dict]) -> list[dict]:
    """
    Quita repeticiones al unir las respuestas de varios trozos. La clave incluye
    sistema y frecuencia a propósito: una misma reacción puede figurar
    legítimamente en dos estratos de frecuencia de la misma ficha, y colapsarla
    por el nombre perdería una anotación verdadera.
    """
    vistos, limpias = set(), []
    for r in reacciones:
        clave = tuple(_clave_norm(r.get(k)) for k in
                      ("reaccion", "sistema", "frecuencia", "principio_activo"))
        if clave not in vistos:
            vistos.add(clave)
            limpias.append(r)
    return limpias


def reprocesar_partiendo(cod: str, info: dict, condicion: str, extractor: str,
                         cliente) -> tuple[list[dict], dict]:
    """
    Reprocesa un documento partiendo la entrada, para que la salida quepa.

    En C y C' se usa el recorrido sección a sección del pipeline original. En
    A y B, que no tienen secciones, se trocea el texto por límites de línea.
    Devuelve las reacciones deduplicadas y la telemetría del reintento.
    """
    if condicion in ("Cp", "C"):
        info_med = {
            "pactivos": info.get("pactivos", {}) or {},
            "comercializado": info.get("comercializado"),
            "num_activos": info.get("num_activos", 0),
            "arbol_contenido": info["payload"],
        }
        with sectional_instrumentado(cliente) as medidas:
            reacciones = fx.extraer_sectional(cod, info_med, cliente, extractor)
        return _deduplicar(reacciones), agregar_medidas(medidas, "whole+sectional")

    trozos = _trocear_texto(info["payload"], config.MAX_CHARS_TROZO)
    reacciones, tin, tout, coste, trunc = [], 0, 0, 0.0, False
    for j, trozo in enumerate(trozos, 1):
        raw, m = cliente(build_prompt_plano(trozo, info, cod, condicion))
        try:
            reacciones.extend(fx.parsear_respuesta(raw))
        except Exception:
            pass
        tin += m["tokens_entrada"]; tout += m["tokens_salida"]
        coste += m["coste_estimado_usd"]; trunc = trunc or m["truncado"]
        print(f"      trozo {j}/{len(trozos)}: {len(trozo):,} car -> "
              f"{m['tokens_salida']:,} tok, trunc={m['truncado']}", flush=True)
    return _deduplicar(reacciones), {
        "estrategia": "whole+troceado", "truncado": trunc, "json_valido": True,
        "n_llamadas": len(trozos), "tokens_entrada": tin, "tokens_salida": tout,
        "coste_estimado_usd": round(coste, 5),
    }


def _trocear_texto(texto: str, max_chars: int) -> list[str]:
    """Parte el texto en trozos por límites de línea, sin cortar líneas."""
    trozos, actual, n = [], [], 0
    for linea in texto.splitlines(keepends=True):
        if n + len(linea) > max_chars and actual:
            trozos.append("".join(actual)); actual, n = [], 0
        actual.append(linea); n += len(linea)
    if actual:
        trozos.append("".join(actual))
    return trozos


def reintentar_truncados(extractor: str, condicion: str) -> None:
    """
    Parchea una celda YA ejecutada sin fallback, reprocesando solo sus
    documentos truncados. Es una comodidad para no repetir una corrida entera;
    el camino REPRODUCIBLE es FALLBACK_TRUNCADO=1, que hace lo mismo dentro de
    la ejecución normal y deja constancia en el nombre y en la huella.
    """
    base = f"{extractor}__{condicion}"
    ruta_pred, ruta_tel = (config.DIR_PRED / f"{base}.json",
                           config.DIR_PRED / f"{base}.telemetria.json")
    if not ruta_pred.exists() or not ruta_tel.exists():
        raise SystemExit(f"No existe la celda {base}. Ejecútala antes.")

    registros = {str(r["id_medicamento"]): r
                 for r in json.load(open(ruta_pred, encoding="utf-8"))}
    telemetria = dict(json.load(open(ruta_tel, encoding="utf-8"))["por_medicamento"])
    truncados = [c for c, v in telemetria.items() if v.get("truncado")]
    if not truncados:
        print(f"{base}: ningún documento truncado."); return
    print(f"{base}: {len(truncados)} truncados -> {truncados}")

    repr_data = json.load(open(config.DIR_REPR / f"{condicion}.json", encoding="utf-8"))
    repr_data.pop("_meta", None)
    cliente = crear_cliente(extractor)

    for i, cod in enumerate(truncados, 1):
        info = repr_data[cod]
        t0 = time.time()
        antes = len(registros.get(cod, {}).get("reacciones", []))
        reacciones, tel = reprocesar_partiendo(cod, info, condicion, extractor, cliente)
        reacciones = completar_pa(reacciones, info)
        registros[cod] = {"id_medicamento": cod,
                          "pactivos": info.get("pactivos", {}) or {},
                          "comercializado": info.get("comercializado"),
                          "reacciones": reacciones}
        tel.update(reintento=True, n_reacciones=len(reacciones),
                   n_reacciones_antes_fallback=antes,
                   n_chars_entrada=info["n_chars"],
                   latencia_s=round(time.time() - t0, 2))
        telemetria[cod] = tel
        print(f"[{i}/{len(truncados)}] {cod}: {antes} -> {len(reacciones)} reacciones "
              f"({tel['estrategia']}, {tel['latencia_s']}s)", flush=True)

    nombre = f"{base}__retry"
    json.dump(list(registros.values()),
              open(config.DIR_PRED / f"{nombre}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"_meta": {"celda": nombre, "extractor": extractor,
                         "condicion": condicion, "estrategia": "retry",
                         "reintentados": truncados, **config.resumen()},
               "por_medicamento": telemetria},
              open(config.DIR_PRED / f"{nombre}.telemetria.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n-> {config.DIR_PRED / f'{nombre}.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Ejecuta una celda de la matriz de ablación")
    p.add_argument("--extractor", required=True, choices=list(config.EXTRACTORES))
    p.add_argument("--condicion", required=True, choices=list(config.CONDICIONES))
    p.add_argument("--estrategia", default=config.ESTRATEGIA_POR_DEFECTO,
                   choices=["auto", "whole", "sectional"])
    p.add_argument("--solo", help="Lista de códigos separados por comas (para pruebas)")
    p.add_argument("--paralelo", type=int, default=None,
                   help="Documentos a la vez. Por defecto 1 para un modelo "
                        "cargado en el proceso y 6 para uno servido con vLLM, "
                        "que es donde el paralelismo rinde.")
    p.add_argument("--rehacer-vacios", action="store_true",
                   help="Con --reanudar, vuelve a procesar los documentos que "
                        "quedaron sin reacciones")
    p.add_argument("--reanudar", action="store_true",
                   help="Continúa una celda interrumpida en lugar de empezar de cero")
    p.add_argument("--reintentar-truncados", action="store_true",
                   help="Vuelve a procesar, partiendo la entrada, los documentos "
                        "cuya respuesta se cortó por max_tokens. Crea una celda "
                        "nueva con sufijo __retry.")
    a = p.parse_args()

    # Antes de cualquier llamada, para que todas las rutas vean el mismo
    # prompt y la telemetría registre la variante.
    aplicar_vocabulario()

    if a.reintentar_truncados:
        reintentar_truncados(a.extractor, a.condicion)
        return

    solo = [c.strip() for c in a.solo.split(",")] if a.solo else None
    # Un modelo servido atiende varias peticiones a la vez y es justo donde
    # está su ventaja; uno cargado en el proceso no gana nada y además
    # multiplicaría la memoria de la caché de atención.
    paralelo = a.paralelo
    if paralelo is None:
        paralelo = config.PARALELO_SERVIDO if config.es_servido(a.extractor) else 1
    ejecutar(a.extractor, a.condicion, a.estrategia, solo, a.reanudar,
             a.rehacer_vacios, max(1, paralelo))


if __name__ == "__main__":
    main()
