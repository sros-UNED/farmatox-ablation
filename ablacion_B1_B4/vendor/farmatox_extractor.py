"""
farmatox_extractor.py
=====================
Pipeline de extracción de reacciones adversas para Neo4j.

Proveedores soportados: anthropic | openai | gemini | llama_local
Credenciales en: .env  (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY)

Salida: reacciones_extraidas.json  — lista de relaciones lista para importar a Neo4j.

Estructura de salida por registro:
{
  "id_medicamento": "56526",
  "pactivos": {"PARACETAMOL": "Acetaminophen", ...},
  "comercializado": true,
  "reacciones": [
    {
      "reaccion":          "Hepatotoxicidad",
      "sistema":           "Trastornos hepatobiliares",
      "sistema_fuente":    "texto" | "deducido" | "desconocido",
      "principio_activo":  "Acetaminophen",
      "pa_fuente":         "seccion" | "medicamento" | "no_especificado",
      "frecuencia":        "Poco frecuente",
      "frecuencia_fuente": "texto" | "deducida" | "no_especificada",
      "seccion_origen":    "Trastornos hepatobiliares > Paracetamol",
      "nivel_seccion":     2
    },
    ...
  ]
}

Nodos Neo4j sugeridos:
  (:Medicamento {id, nombre, comercializado})
  (:PrincipioActivo {nombre_es, nombre_en})
  (:ReaccionAdversa {nombre})
  (:Sistema {nombre})

Relaciones Neo4j:
  (:Medicamento)-[:CONTIENE]->(:PrincipioActivo)
  (:PrincipioActivo)-[:CAUSA {frecuencia, frecuencia_fuente, seccion_origen}]->(:ReaccionAdversa)
  (:ReaccionAdversa)-[:AFECTA]->(:Sistema)

ESTRATEGIA DE EXTRACCIÓN:
  - Estrategia "todo junto" (WHOLE): se serializa el árbol completo del medicamento
    y se envía en una sola llamada. Recomendada para modelos con contexto grande
    (claude-opus-4, gpt-4o, gpt-5, gemini-1.5-pro…).
  - Estrategia "por secciones" (SECTIONAL): cuando el árbol no cabe en el contexto,
    se procesa sección a sección con contexto acumulado (comportamiento original).
  El umbral se controla con MAX_CHARS_WHOLE_STRATEGY (ver configuración).
"""

# ── stdlib ──────────────────────────────────────────────────────────────────
import json
import os
import re
import sys
import logging
from pathlib import Path
from typing import Any

# ── third-party ─────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
except ImportError:
    print("[WARN] python-dotenv no instalado. Ejecuta: pip install python-dotenv")
    def load_dotenv(*a, **kw): pass

# ============================================================
# CONFIGURACIÓN — edita aquí o sobreescribe con variables de
# entorno / argumentos CLI
# ============================================================

# Fichero .env en la raíz del repositorio (vendor/ → ablacion_B1_B4/ → raíz).
# Se puede apuntar a otro con la variable de entorno FARMATOX_ENV.
ENV_FILE = Path(os.getenv("FARMATOX_ENV", Path(__file__).resolve().parents[2] / ".env"))

PROVEEDOR_ACTIVO = os.getenv("PROVEEDOR", "openai")
# opciones: "anthropic" | "openai" | "gemini" | "llama_local"

# Modelos por proveedor (sobrescribibles con variable de entorno)
MODELO_ANTHROPIC = os.getenv("MODELO_ANTHROPIC", "claude-sonnet-4-5")
MODELO_OPENAI    = os.getenv("MODELO_OPENAI",    "gpt-4o")
MODELO_GEMINI    = os.getenv("MODELO_GEMINI",    "gemini-1.5-flash")

# Si el árbol completo serializado del medicamento supera este número de
# caracteres se usa estrategia SECTIONAL; si no, WHOLE (una sola llamada).
# ~120 000 chars ≈ 30 000 tokens, cómodo para modelos con 128k context.
MAX_CHARS_WHOLE_STRATEGY = int(os.getenv("MAX_CHARS_WHOLE", "120000"))

# Número máximo de tokens a pedir al modelo en la respuesta
MAX_TOKENS_RESPUESTA = int(os.getenv("MAX_TOKENS_RESP", "16000"))

# Para la estrategia SECTIONAL: cuántos caracteres del contexto mantener
CONTEXT_TRIM_CHARS = int(os.getenv("CONTEXT_TRIM_CHARS", "6000"))

LLAMA_MODEL_ID = os.getenv(
    "LLAMA_MODEL_ID",
    "meta-llama/Meta-Llama-3-8B-Instruct",
)

# ── logging ──────────────────────────────────────────────────────────────────
# Eliminar handlers previos (Jupyter añade los suyos automáticamente)
logging.root.handlers.clear() #<-- AÑADIDO solo para jupyter, en script normal no hace falta TODO: revisar si esto afecta a la salida por pantalla en jupyter, si es así habría que añadir un StreamHandler además del FileHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("farmatox_extractor.log", encoding="utf-8", mode="w"),
    ],
)
log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        #logging.StreamHandler(sys.stdout), <<-- TODO esto solo es para sacar por pantalla
        logging.FileHandler("farmatox_extractor.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ============================================================
# CARGA DE CREDENCIALES
# ============================================================

def cargar_credenciales() -> None:
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=True)
        log.info("Credenciales cargadas desde %s", ENV_FILE)
    else:
        log.warning(
            "No se encontró el fichero .env en %s. "
            "Se usarán las variables de entorno del sistema.", ENV_FILE,
        )


# ============================================================
# INICIALIZACIÓN DE MODELOS
# ============================================================

def inicializar_modelo(proveedor: str) -> Any:
    if proveedor == "anthropic":
        import anthropic
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("Falta ANTHROPIC_API_KEY en el entorno / .env")
        client = anthropic.Anthropic(api_key=api_key)
        log.info("Proveedor: Anthropic (%s)", MODELO_ANTHROPIC)
        return client

    elif proveedor == "openai":
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("Falta OPENAI_API_KEY en el entorno / .env")
        client = OpenAI(api_key=api_key)
        log.info("Proveedor: OpenAI (%s)", MODELO_OPENAI)
        return client

    elif proveedor == "gemini":
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("Falta GEMINI_API_KEY en el entorno / .env")
        genai.configure(api_key=api_key)
        modelo = genai.GenerativeModel(MODELO_GEMINI)
        log.info("Proveedor: Google Gemini (%s)", MODELO_GEMINI)
        return modelo

    elif proveedor == "llama_local":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        log.info("Cargando %s en GPU (esto puede tardar)...", LLAMA_MODEL_ID)
        tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)
        modelo = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        log.info("Llama cargado correctamente.")
        return (tokenizer, modelo)

    else:
        raise ValueError(
            f"Proveedor desconocido: '{proveedor}'. "
            "Elige entre anthropic | openai | gemini | llama_local"
        )


# ============================================================
# PROMPTS
# ============================================================

# ── Sistema (compartido) ────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
Eres un sistema experto en farmacovigilancia con conocimiento profundo de MedDRA,
las fichas técnicas de la EMA y la terminología farmacológica en español e inglés.

Tu única tarea es extraer TODAS las reacciones adversas del texto que recibes y
devolverlas en JSON estricto.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REGLAS DE EXTRACCIÓN (SIN EXCEPCIONES)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. EXHAUSTIVIDAD — Extrae TODAS las reacciones adversas que aparezcan en el texto,
   incluyendo las que estén en:
   - Listas con bullet points o guiones, aunque sean largas.
   - Tablas en formato Markdown o HTML simplificado.
   - Texto corrido con enumeraciones separadas por comas o punto y coma.
   - Subsecciones anidadas con encabezados.
   No omitas ninguna aunque parezca menor o repetitiva (duplicados se filtran después).

2. FORMATO DE SALIDA — Devuelve ÚNICAMENTE un array JSON válido.
   Sin explicaciones, sin markdown, sin texto extra, sin backticks.

3. CAMPOS OBLIGATORIOS por elemento del array:
   {
     "reaccion"          : "<nombre de la reacción adversa>",
     "sistema"           : "<sistema orgánico MedDRA>",
     "sistema_fuente"    : "texto" | "deducido" | "desconocido",
     "principio_activo"  : "<nombre canónico EN del P.A., o 'NO_ESPECIFICADO'>",
     "pa_fuente"         : "seccion" | "medicamento" | "no_especificado",
     "frecuencia"        : "Muy frecuente" | "Frecuente" | "Poco frecuente" |
                           "Rara" | "Muy rara" | "Frecuencia no conocida" | "No especificada",
     "frecuencia_fuente" : "texto" | "deducida" | "no_especificada"
   }

4. SISTEMA ORGÁNICO:
   - Usa siempre la terminología MedDRA en español.
   - Si el texto agrupa las reacciones bajo un encabezado de sistema, ese es el valor.
   - Si no aparece explícitamente, dedúcelo con conocimiento médico y pon "deducido".

5. PRINCIPIO ACTIVO:
   - Si la sección está encabezada por el nombre de un P.A., úsalo ("seccion").
   - Si el medicamento tiene un solo P.A., úsalo ("medicamento").
   - Si hay varios P.A. y la sección no especifica cuál, usa "NO_ESPECIFICADO"
     ("no_especificado").
   - Normaliza siempre al nombre canónico en inglés (INN).

6. FRECUENCIA:
   - Mapea expresiones del texto a las categorías EMA estándar.
     Ejemplos: "muy frecuentes (≥1/10)" → "Muy frecuente",
               "frecuentes (≥1/100 a <1/10)" → "Frecuente",
               "poco frecuentes (≥1/1.000 a <1/100)" → "Poco frecuente",
               "raras (≥1/10.000 a <1/1.000)" → "Rara",
               "muy raras (<1/10.000)" → "Muy rara",
               "frecuencia no conocida" → "Frecuencia no conocida".
   - Si el texto agrupa varias reacciones bajo un mismo nivel de frecuencia,
     aplica ese nivel a CADA UNA de ellas.
   - Si no hay información, usa "No especificada" y "no_especificada".

7. TABLAS — Cuando el texto incluya tablas (Markdown o HTML simplificado):
   - Interpreta correctamente las columnas de sistema, reacción y frecuencia.
   - Cada celda que contenga una reacción adversa genera un elemento en el array.

8. ARRAY VACÍO — Si el texto no contiene ninguna reacción adversa, devuelve [].
"""

# ── User prompt para estrategia WHOLE ──────────────────────────────────────
def _build_prompt_whole(info_med: dict, id_med: str) -> str:
    """Construye el prompt completo para procesar un medicamento de una sola vez."""
    pactivos     = info_med.get("pactivos", {})
    comercializado = info_med.get("comercializado")
    num_activos  = info_med.get("num_activos", 0)
    arbol        = info_med.get("arbol_contenido", {})

    pa_str = (
        ", ".join(f"{es} ({en})" if en else es for es, en in pactivos.items())
        if pactivos else "no disponible"
    )

    arbol_json = json.dumps(arbol, ensure_ascii=False, indent=2)

    return f"""\
━━━ MEDICAMENTO ━━━
ID: {id_med}
Principios activos: {pa_str}
Comercializado: {comercializado}
Número de principios activos: {num_activos}

━━━ ÁRBOL DE CONTENIDO COMPLETO (sección 4.8) ━━━
El siguiente objeto JSON representa la estructura completa de la sección de
reacciones adversas de la ficha técnica. Cada nodo puede tener:
  - "nivel": profundidad del encabezado
  - "markdown": texto en formato Markdown (puede contener tablas Markdown)
  - "tablas_html": lista de tablas en HTML simplificado
  - "subsecciones": subnodos con la misma estructura

Extrae TODAS las reacciones adversas que encuentres en cualquier nodo,
respetando la jerarquía para inferir el sistema orgánico y el principio activo.
Incluye en "seccion_origen" la ruta jerárquica (p.ej. "Trastornos hepatobiliares > Paracetamol")
y en "nivel_seccion" el valor numérico del campo "nivel" del nodo donde aparece la reacción.

ÁRBOL:
{arbol_json}
"""

# ── User prompt para estrategia SECTIONAL (sección individual) ─────────────
def _build_prompt_sectional(
    contexto_previo: str,
    texto_seccion: str,
    nombre_seccion: str,
    pactivos_medicamento: dict,
    num_activos: int,
) -> str:
    pa_str = (
        ", ".join(f"{es} ({en})" if en else es for es, en in pactivos_medicamento.items())
        if pactivos_medicamento else "no disponible"
    )
    return f"""\
PRINCIPIOS ACTIVOS DEL MEDICAMENTO ({num_activos} en total): {pa_str}
SECCIÓN ACTUAL: {nombre_seccion}

CONTEXTO PREVIO (reacciones ya extraídas — NO duplicar):
{contexto_previo if contexto_previo else "[]"}

TEXTO A ANALIZAR:
{texto_seccion}
"""


# ============================================================
# LLAMADA AL MODELO
# ============================================================

def llamar_al_modelo(
    cliente: Any,
    proveedor: str,
    user_content: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Envía el prompt al proveedor y devuelve la respuesta en bruto."""

    if proveedor == "anthropic":
        response = cliente.messages.create(
            model=MODELO_ANTHROPIC,
            max_tokens=MAX_TOKENS_RESPUESTA,
            system=system_prompt,
            messages=[{"role": "user", "content": user_content}],
        )
        return response.content[0].text.strip()

    elif proveedor == "openai":
        response = cliente.chat.completions.create(
            model=MODELO_OPENAI,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_content},
            ],
            temperature=0,
            max_tokens=MAX_TOKENS_RESPUESTA,
            # No forzamos json_object porque necesitamos que el modelo
            # devuelva un array, no un objeto, y algunos modelos fallan con eso.
        )
        return response.choices[0].message.content.strip()

    elif proveedor == "gemini":
        import google.generativeai as genai
        prompt = f"INSTRUCCIONES:\n{system_prompt}\n\n{user_content}"
        response = cliente.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.0,
                max_output_tokens=MAX_TOKENS_RESPUESTA,
            ),
        )
        return response.text.strip()

    elif proveedor == "llama_local":
        tokenizer, modelo = cliente
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ]
        input_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(modelo.device)
        outputs = modelo.generate(
            input_ids,
            max_new_tokens=MAX_TOKENS_RESPUESTA,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(
            outputs[0][input_ids.shape[-1]:],
            skip_special_tokens=True,
        ).strip()

    raise ValueError(f"Proveedor no manejado: {proveedor}")


# ============================================================
# PARSEO SEGURO DE LA RESPUESTA
# ============================================================

_JSON_ARRAY_RE  = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parsear_respuesta(raw: str) -> list[dict]:
    """
    Extrae un array JSON de la respuesta del LLM.
    Acepta:
      - array puro
      - objeto con una clave cuyo valor es el array
      - texto con el array envuelto en backticks markdown
    """
    clean = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()

    # Intento directo
    try:
        parsed = json.loads(clean)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            # El modelo devolvió {"reacciones": [...]} u similar
            for v in parsed.values():
                if isinstance(v, list):
                    return v
            if "reaccion" in parsed:
                return [parsed]
        return []
    except json.JSONDecodeError:
        pass

    # Extraer primer array con regex
    m = _JSON_ARRAY_RE.search(clean)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

     # ── JSON truncado: ¿empieza como array? ────────────────────────────────
    if clean.startswith("["):
        recuperadas = _recuperar_json_truncado(clean)
        truncado_en = raw.count('"reaccion"')
        log.warning(
            "  [!] JSON truncado — %d reacciones en texto, %d recuperadas y grabadas. "
            "Revisa el log para más detalles.",
            truncado_en, len(recuperadas),
        )
        return recuperadas   # señal de truncado → reintentar

    log.warning("No se pudo parsear la respuesta del modelo:\n%s", raw[:500])
    return []

# ============================================================
# ESTRATEGIA WHOLE: TODO EL ÁRBOL EN UNA SOLA LLAMADA
# ============================================================
def _recuperar_json_truncado(clean: str) -> list[dict]:
    """
    Dado un array JSON incompleto, extrae todos los objetos completos
    que llegaron antes del corte y devuelve la lista.
    """
    objetos = []
    depth = 0
    inicio = None

    for i, ch in enumerate(clean):
        if ch == "{":
            if depth == 0:
                inicio = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and inicio is not None:
                fragmento = clean[inicio:i+1]
                try:
                    obj = json.loads(fragmento)
                    if isinstance(obj, dict) and "reaccion" in obj:
                        objetos.append(obj)
                except json.JSONDecodeError:
                    pass
                inicio = None

    return objetos

def extraer_whole(
    id_med: str,
    info_med: dict,
    cliente: Any,
    proveedor: str,
) -> list[dict]:
    """
    Envía el árbol completo del medicamento al modelo de una sola vez.
    Más preciso y con mayor recall que la estrategia sectional porque el modelo
    tiene todo el contexto jerárquico desde el principio.
    """
    log.info("  Estrategia WHOLE — árbol completo en una llamada.")
    user_content = _build_prompt_whole(info_med, id_med)
    raw = llamar_al_modelo(cliente, proveedor, user_content)
    reacciones = parsear_respuesta(raw)

    # Enriquecer con PA si el LLM no lo dedujo pero el medicamento tiene uno solo
    pactivos = info_med.get("pactivos", {})
    num_activos = info_med.get("num_activos", len(pactivos))
    for r in reacciones:
        if r.get("principio_activo") == "NO_ESPECIFICADO" and num_activos == 1:
            pa_unico = _pa_unico(pactivos)
            if pa_unico:
                r["principio_activo"] = pa_unico
                r["pa_fuente"] = "medicamento"

    log.info("  [OK] %d reacciones extraídas en estrategia WHOLE.", len(reacciones))
    return reacciones


# ============================================================
# ESTRATEGIA SECTIONAL: SECCIÓN A SECCIÓN
# ============================================================

def extraer_sectional(
    id_med: str,
    info_med: dict,
    cliente: Any,
    proveedor: str,
) -> list[dict]:
    """
    Procesa el árbol sección a sección, acumulando contexto.
    Se usa cuando el árbol es demasiado grande para la estrategia WHOLE.
    """
    log.info("  Estrategia SECTIONAL — procesamiento por secciones.")
    pactivos    = info_med.get("pactivos", {})
    num_activos = info_med.get("num_activos", len(pactivos))
    arbol       = info_med.get("arbol_contenido", {})

    contexto_acumulado: list[dict] = []
    todas_las_reacciones: list[dict] = []

    recorrer_arbol_sectional(
        nodo=arbol,
        cliente=cliente,
        proveedor=proveedor,
        pactivos_medicamento=pactivos,
        num_activos=num_activos,
        contexto_acumulado=contexto_acumulado,
        todas_las_reacciones=todas_las_reacciones,
        ruta_actual="",
    )
    return todas_las_reacciones


def recorrer_arbol_sectional(
    nodo: dict,
    cliente: Any,
    proveedor: str,
    pactivos_medicamento: dict,
    num_activos: int,
    contexto_acumulado: list,
    todas_las_reacciones: list,
    ruta_actual: str = "",
) -> None:
    """Recorre el árbol recursivamente, extrayendo sección a sección."""

    for nombre_seccion, datos_seccion in nodo.items():
        if not isinstance(datos_seccion, dict):
            continue

        ruta_seccion = f"{ruta_actual} > {nombre_seccion}".lstrip(" > ")
        nivel = datos_seccion.get("nivel", 0)

        # Construir texto enriquecido de la sección
        texto_seccion = _serializar_seccion(datos_seccion, nombre_seccion)

        if texto_seccion:
            # Gestión de contexto: recortar si se acerca al límite
            ctx_str = json.dumps(contexto_acumulado, ensure_ascii=False)
            if len(ctx_str) + len(texto_seccion) > MAX_CHARS_WHOLE_STRATEGY // 2:
                log.warning(
                    "  [!] Contexto grande en '%s'. Recortando a últimos %d chars.",
                    nombre_seccion, CONTEXT_TRIM_CHARS,
                )
                ctx_str = ctx_str[-CONTEXT_TRIM_CHARS:]

            log.info("  -> Sección: '%s'", ruta_seccion)
            user_content = _build_prompt_sectional(
                ctx_str, texto_seccion, nombre_seccion,
                pactivos_medicamento, num_activos,
            )
            raw = llamar_al_modelo(cliente, proveedor, user_content)
            nuevas = parsear_respuesta(raw)

            for r in nuevas:
                r["seccion_origen"] = ruta_seccion
                r["nivel_seccion"]  = nivel

                # Intentar inferir PA desde el título si el modelo no lo hizo
                if r.get("principio_activo") == "NO_ESPECIFICADO":
                    pa_inferido = _inferir_pa_desde_titulo(nombre_seccion, pactivos_medicamento)
                    if pa_inferido:
                        r["principio_activo"] = pa_inferido
                        r["pa_fuente"] = "seccion"
                    elif num_activos == 1:
                        pa_unico = _pa_unico(pactivos_medicamento)
                        if pa_unico:
                            r["principio_activo"] = pa_unico
                            r["pa_fuente"] = "medicamento"

            todas_las_reacciones.extend(nuevas)
            contexto_acumulado.extend(nuevas)
            log.info("     [OK] %d reacciones extraídas.", len(nuevas))

        # Descender en subsecciones
        subsecciones = datos_seccion.get("subsecciones", {})
        if subsecciones:
            recorrer_arbol_sectional(
                nodo=subsecciones,
                cliente=cliente,
                proveedor=proveedor,
                pactivos_medicamento=pactivos_medicamento,
                num_activos=num_activos,
                contexto_acumulado=contexto_acumulado,
                todas_las_reacciones=todas_las_reacciones,
                ruta_actual=ruta_seccion,
            )


# ============================================================
# SERIALIZACIÓN DE SECCIÓN PARA EL PROMPT
# ============================================================

def _serializar_seccion(datos_seccion: dict, nombre_seccion: str) -> str:
    """
    Construye un texto rico que combina markdown, tablas HTML (convertidas a
    Markdown limpio) y los metadatos relevantes del nodo.

    Se incluyen también las subsecciones de PRIMER nivel de profundidad de forma
    resumida para dar contexto al modelo sin explotar el contexto.
    """
    fragmentos: list[str] = []

    nivel = datos_seccion.get("nivel", 0)
    prefix = "#" * max(nivel, 1)
    fragmentos.append(f"{prefix} {nombre_seccion}")

    markdown = datos_seccion.get("markdown", "").strip()
    if markdown:
        fragmentos.append(markdown)

    for tabla_html in datos_seccion.get("tablas_html", []):
        md_tabla = _html_tabla_a_markdown(tabla_html)
        if md_tabla:
            fragmentos.append(md_tabla)

    return "\n\n".join(fragmentos).strip()


def _html_tabla_a_markdown(html: str) -> str:
    """
    Convierte una tabla HTML a Markdown preservando la estructura de columnas.
    Extrae encabezados <th> y celdas <td> respetando las filas <tr>.
    """
    # Extraer filas
    filas = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
    if not filas:
        # Sin filas — extraer texto plano como fallback
        texto = re.sub(r"<[^>]+>", " ", html)
        return re.sub(r"\s+", " ", texto).strip()

    tabla_md: list[str] = []
    encabezados_puestos = False

    for fila in filas:
        # Encabezados
        ths = re.findall(r"<th[^>]*>(.*?)</th>", fila, re.DOTALL | re.IGNORECASE)
        # Celdas
        tds = re.findall(r"<td[^>]*>(.*?)</td>", fila, re.DOTALL | re.IGNORECASE)

        celdas = ths if ths else tds
        if not celdas:
            continue

        # Limpiar HTML interno de cada celda
        celdas_limpias = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip()
            for c in celdas
        ]

        tabla_md.append("| " + " | ".join(celdas_limpias) + " |")

        # Insertar línea separadora después de la cabecera
        if ths and not encabezados_puestos:
            tabla_md.append("| " + " | ".join(["---"] * len(celdas_limpias)) + " |")
            encabezados_puestos = True

    return "\n".join(tabla_md)


# ============================================================
# HELPERS
# ============================================================

def _pa_unico(pactivos: dict) -> str | None:
    """Devuelve el nombre canónico EN del P.A. si el medicamento tiene exactamente uno."""
    if len(pactivos) != 1:
        return None
    es, en = next(iter(pactivos.items()))
    return en if en else es


def _inferir_pa_desde_titulo(titulo: str, pactivos: dict) -> str | None:
    """
    Comprueba si el título de una sección contiene (de forma aproximada)
    el nombre español o inglés de algún principio activo del medicamento.
    """
    titulo_lower = titulo.lower()
    for nombre_es, nombre_en in pactivos.items():
        if nombre_es and nombre_es.lower() in titulo_lower:
            return nombre_en or nombre_es
        if nombre_en and nombre_en.lower() in titulo_lower:
            return nombre_en
    return None


def _guardar_json(datos: list, ruta: Path) -> None:
    """Escritura atómica vía fichero temporal."""
    tmp = ruta.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    tmp.replace(ruta)


# ============================================================
# LÓGICA PRINCIPAL
# ============================================================

def procesar_fichas_tecnicas(
    ruta_json_entrada: str | Path,
    ruta_json_salida:  str | Path,
    proveedor: str = PROVEEDOR_ACTIVO, 
    ruta_excel_evaluacion: str | Path | None = None,   # ← nuevo TODO: quitar este argumento si no se va a usar el filtro de evaluación
) -> None:

    cargar_credenciales()
    cliente = inicializar_modelo(proveedor)

    ruta_entrada = Path(ruta_json_entrada)
    ruta_salida  = Path(ruta_json_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    
    codigos_evaluacion: set[str] = set()
    if ruta_excel_evaluacion:
            import pandas as pd
            import warnings
            warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
            df_eval = pd.read_excel(ruta_excel_evaluacion, dtype=str)
            df_eval.columns = [c.strip().upper() for c in df_eval.columns]
            codigos_evaluacion = set(df_eval["CODIGO"].str.strip().dropna().unique())
            log.info("Filtro activo: %d medicamentos del Excel de evaluación.", len(codigos_evaluacion))
    else:
            log.info("Procesando medicamento %d/%d: ID %s", idx, total, id_med)

    log.info("Leyendo %s ...", ruta_entrada)
    with open(ruta_entrada, "r", encoding="utf-8") as f:
        datos_entrada: dict = json.load(f)
    log.info("  %d medicamentos cargados.", len(datos_entrada))
    resultados: list[dict] = []
    total = len(datos_entrada)
    
    for idx, (id_med, info_med) in enumerate(datos_entrada.items(), start=1):
        """if idx > 10:
            break  # ← LÍMITE PARA PRUEBAS; quitar para procesar TODO
        """
        if codigos_evaluacion and id_med not in codigos_evaluacion:
            continue
        
        print(f"[{idx}/{total}] {id_med}", flush=True)
        log.info("\n[%d/%d] Medicamento ID: %s", idx, total, id_med)
        pactivos    = info_med.get("pactivos", {})
        comerc      = info_med.get("comercializado", None)
        num_activos = info_med.get("num_activos", 0)
        arbol       = info_med.get("arbol_contenido", {})
        

        if not arbol:
            log.info("  Sin árbol de contenido. Saltando.")
            continue

        # Decidir estrategia según tamaño del árbol serializado
        arbol_serializado = json.dumps(arbol, ensure_ascii=False)
        if len(arbol_serializado) <= MAX_CHARS_WHOLE_STRATEGY:
            reacciones = extraer_whole(id_med, info_med, cliente, proveedor)
        else:
            log.info(
                "  Árbol grande (%d chars > %d). Usando estrategia SECTIONAL.",
                len(arbol_serializado), MAX_CHARS_WHOLE_STRATEGY,
            )
            reacciones = extraer_sectional(id_med, info_med, cliente, proveedor)

        resultados.append({
            "id_medicamento": id_med,
            "pactivos":       pactivos,
            "num_activos":    num_activos,
            "comercializado": comerc,
            "reacciones":     reacciones,
        })

        _guardar_json(resultados, ruta_salida)
        log.info(
            "  Guardado incremental: %d registros, %d reacciones en este medicamento.",
            len(resultados), len(reacciones),
        )

    log.info("\n✅ Proceso finalizado. %d medicamentos procesados.", len(resultados))
    log.info("   Resultado en: %s", ruta_salida)


# ============================================================
# UTILIDAD: EXPORTAR A CSV PARA NEO4J
# ============================================================

def exportar_csvs_neo4j(
    ruta_json:  str | Path,
    directorio: str | Path = "neo4j_import",
) -> None:
    """
    Genera los ficheros CSV listos para neo4j-admin import:

      nodes_medicamento.csv
      nodes_principio_activo.csv
      nodes_reaccion.csv
      nodes_sistema.csv
      rels_contiene.csv
      rels_causa.csv
      rels_afecta.csv
    """
    import csv

    out = Path(directorio)
    out.mkdir(parents=True, exist_ok=True)

    with open(ruta_json, "r", encoding="utf-8") as f:
        datos: list[dict] = json.load(f)

    medicamentos: dict[str, dict] = {}
    principios:   set[str]        = set()
    reacciones:   set[str]        = set()
    sistemas:     set[str]        = set()
    contiene:     set[tuple]      = set()
    causa:        list[dict]      = []
    afecta:       set[tuple]      = set()

    for registro in datos:
        id_med = registro["id_medicamento"]
        medicamentos[id_med] = {
            "id":             id_med,
            "comercializado": registro.get("comercializado"),
            "num_activos":    registro.get("num_activos", 0),
        }

        for es, en in registro.get("pactivos", {}).items():
            #pa = en if en else es <- quitado para que guarde siempre el español
            pa = es
            principios.add(pa)
            contiene.add((id_med, pa))

        for r in registro.get("reacciones", []):
            reaccion = r.get("reaccion", "").strip()
            sistema  = r.get("sistema",  "Desconocido").strip() or "Desconocido"
            pa_raw   = r.get("principio_activo", "NO_ESPECIFICADO").strip()
            freq     = r.get("frecuencia", "No especificada")
            freq_src = r.get("frecuencia_fuente", "")
            seccion  = r.get("seccion_origen", "")

            if not reaccion:
                continue

            reacciones.add(reaccion)
            sistemas.add(sistema)
            causa.append({
                "start":             pa_raw,
                "end":               reaccion,
                "id_medicamento":    id_med,
                "frecuencia":        freq,
                "frecuencia_fuente": freq_src,
                "seccion_origen":    seccion,
            })
            afecta.add((reaccion, sistema))

    def _write(path, rows, fieldnames):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        log.info("Escrito: %s (%d filas)", path, len(rows))

    _write(out / "nodes_medicamento.csv",
           list(medicamentos.values()),
           ["id", "comercializado", "num_activos"])
    _write(out / "nodes_principio_activo.csv",
           [{"nombre": p} for p in sorted(principios)],
           ["nombre"])
    _write(out / "nodes_reaccion.csv",
           [{"nombre": r} for r in sorted(reacciones)],
           ["nombre"])
    _write(out / "nodes_sistema.csv",
           [{"nombre": s} for s in sorted(sistemas)],
           ["nombre"])
    _write(out / "rels_contiene.csv",
           [{"id_medicamento": m, "principio_activo": p} for m, p in sorted(contiene)],
           ["id_medicamento", "principio_activo"])
    _write(out / "rels_causa.csv",
           causa,
           ["start", "end", "id_medicamento", "frecuencia",
            "frecuencia_fuente", "seccion_origen"])
    _write(out / "rels_afecta.csv",
           [{"reaccion": r, "sistema": s} for r, s in sorted(afecta)],
           ["reaccion", "sistema"])

    log.info("\n✅ CSVs para Neo4j generados en: %s", out)
    _print_cypher_import_hint(out)


def _print_cypher_import_hint(out: Path) -> None:
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  Comandos Cypher de importación (ejecutar en Neo4j Browser)  ║
╚══════════════════════════════════════════════════════════════╝

// 1. Nodos Medicamento
LOAD CSV WITH HEADERS FROM 'file:///{out}/nodes_medicamento.csv' AS row
MERGE (:Medicamento {{id: row.id, comercializado: row.comercializado, num_activos: toInteger(row.num_activos)}});

// 2. Nodos PrincipioActivo
LOAD CSV WITH HEADERS FROM 'file:///{out}/nodes_principio_activo.csv' AS row
MERGE (:PrincipioActivo {{nombre: row.nombre}});

// 3. Nodos ReaccionAdversa
LOAD CSV WITH HEADERS FROM 'file:///{out}/nodes_reaccion.csv' AS row
MERGE (:ReaccionAdversa {{nombre: row.nombre}});

// 4. Nodos Sistema
LOAD CSV WITH HEADERS FROM 'file:///{out}/nodes_sistema.csv' AS row
MERGE (:Sistema {{nombre: row.nombre}});

// 5. Relación CONTIENE
LOAD CSV WITH HEADERS FROM 'file:///{out}/rels_contiene.csv' AS row
MATCH (m:Medicamento {{id: row.id_medicamento}}), (p:PrincipioActivo {{nombre: row.principio_activo}})
MERGE (m)-[:CONTIENE]->(p);

// 6. Relación CAUSA
LOAD CSV WITH HEADERS FROM 'file:///{out}/rels_causa.csv' AS row
MATCH (p:PrincipioActivo {{nombre: row.start}}), (r:ReaccionAdversa {{nombre: row.end}})
MERGE (p)-[c:CAUSA {{id_medicamento: row.id_medicamento}}]->(r)
SET c.frecuencia        = row.frecuencia,
    c.frecuencia_fuente = row.frecuencia_fuente,
    c.seccion_origen    = row.seccion_origen;

// 7. Relación AFECTA
LOAD CSV WITH HEADERS FROM 'file:///{out}/rels_afecta.csv' AS row
MATCH (r:ReaccionAdversa {{nombre: row.reaccion}}), (s:Sistema {{nombre: row.sistema}})
MERGE (r)-[:AFECTA]->(s);
""")


