"""
config.py — parámetros FIJOS de la matriz de ablación B1 + B4.
================================================================

Este fichero es el "contrato de comparabilidad". Todas las celdas de la matriz
tienen que ejecutarse con estos valores; si se cambia uno a mitad de la matriz
las celdas dejan de ser comparables entre sí.

Para garantizarlo, `ejecutar_celda.py` y `evaluar_celda.py` escriben en cada
fichero de salida el hash de este módulo (`huella_config()`), y
`agregar_matriz.py` se niega a agregar celdas con huellas distintas.

IMPORTANTE — el umbral del matcher:
    En el evaluador original (`vendor/farmatox_evaluador.py`) la función
    `son_equivalentes()` toma el umbral como valor por defecto del argumento,
    ligado EN TIEMPO DE DEFINICIÓN a la variable de módulo SIM_THRESHOLD, y
    siempre se la llama sin pasar `umbral`. Por eso la opción `--umbral` del
    entry point original NO tiene efecto: reasignar SIM_THRESHOLD después del
    import no cambia el valor por defecto ya ligado. La única forma correcta de
    fijarlo es exportar la variable de entorno SIM_THRESHOLD ANTES de importar
    el módulo, que es lo que hace `evaluar_celda.py`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────
# RUTAS
# ──────────────────────────────────────────────────────────────────────

RAIZ = Path(__file__).resolve().parent            # .../farmatox/ablacion_B1_B4
BASE = RAIZ.parent                                # .../farmatox

# Fichero .env de la raíz del repositorio: credenciales (OPENAI_API_KEY) y
# rutas locales (FARMATOX_OUTPUTS, ...). No se versiona; la plantilla es
# .env.example. Se puede apuntar a otro con FARMATOX_ENV.
ENV_FILE = Path(os.getenv("FARMATOX_ENV", BASE / ".env"))

# Se lee al importar, SIN pisar lo que ya esté definido en el entorno, para que
# las rutas de este módulo se puedan fijar en el .env.
try:
    from dotenv import load_dotenv
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=False)
except (ImportError, OSError):
    pass

# Salidas de los notebooks del pipeline (pipeline/). Por defecto, la carpeta
# salidas_pipeline/ de la raíz del repositorio, que no se versiona; si los
# ficheros están en otro sitio, se indica con FARMATOX_OUTPUTS en el .env.
OUTPUTS = Path(os.getenv("FARMATOX_OUTPUTS", BASE / "salidas_pipeline")).expanduser()

# Entrada: árbol de contenido por medicamento, con principios activos ya
# canonicalizados. Es la salida del notebook 4 (~318 MB).
FICHAS_JSON = Path(os.getenv("FICHAS_JSON", OUTPUTS / "secciones_con_consenso_OK.json"))

# DataFrame del notebook 2 con el HTML original de la sección 4.8 (~2,3 GB).
# Es la FUENTE CORRECTA para la condición A: es el mismo snapshot con el que se
# construyeron los árboles. Descargar el HTML de CIMA hoy compararía dos textos
# distintos, porque las fichas técnicas se actualizan.
MEDICAMENTOS_PKL = Path(os.getenv("MEDICAMENTOS_PKL", OUTPUTS / "medicamentos.pkl"))

# Predicciones de la corrida publicada (para comprobaciones de consistencia).
PREDICCIONES_PUBLICADAS = OUTPUTS / "reacciones_extraidas_EVALUACION.json"

# Ground truth anotado (26 fármacos).
GROUND_TRUTH_XLSX = Path(
    os.getenv("GROUND_TRUTH_XLSX", BASE / "ground_truth_meddra_limpio.xlsx")
)

# Directorios de trabajo (se crean solos).
DIR_REPR       = RAIZ / "representaciones"   # A/B/C'/C materializadas
DIR_PRED       = RAIZ / "predicciones"       # salida de ejecutar_celda.py
# Respuesta en bruto de los documentos cuyo parseo no devuelve nada. Sin esto
# no hay forma de distinguir un modelo que se niega a responder de uno que se
# degenera en un bucle de repetición, y es justo el análisis de errores que
# pide un revisor.
DIR_CRUDAS     = RAIZ / "respuestas_crudas"
DIR_EVAL       = RAIZ / "evaluaciones"       # salida de evaluar_celda.py
DIR_MATRIZ     = RAIZ / "matriz"             # tabla y figuras finales
DIR_CACHE_HTML = RAIZ / "cache_html_cima"    # HTML crudo de CIMA (condición A)

for _d in (DIR_REPR, DIR_PRED, DIR_CRUDAS, DIR_EVAL, DIR_MATRIZ, DIR_CACHE_HTML):
    _d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# EJE 1 — REPRESENTACIONES DE ENTRADA
# ──────────────────────────────────────────────────────────────────────
# A  : fragmento HTML de la sección 4.8 tal como lo devuelve la API de CIMA
# B  : texto plano linealizado, sin jerarquía y sin marcas de encabezado
# Cp : árbol jerárquico SIN canonicalización de principio activo  (C-prima)
# C  : árbol jerárquico CON canonicalización RxNorm  (sistema publicado)
CONDICIONES = ("A", "B", "Cp", "C")

# ──────────────────────────────────────────────────────────────────────
# EJE 2 — EXTRACTORES
# ──────────────────────────────────────────────────────────────────────
# Sólo OpenAI y Llama local: no hay licencia de API de Anthropic.
EXTRACTORES = ("gpt-4o", "llama-3-8b", "llama-3.1-8b",
                "llama-3.3-70b-fp8", "llama-3.3-70b-nf4",
                "mistral-nemo-12b", "qwen2.5-7b", "gpt-oss-120b", "qwen3-32b")

# Cada alias de extractor fija su modelo. El alias viaja en el nombre de la
# celda, así que el modelo concreto es un EJE de la matriz, no un parámetro
# compartido del protocolo: dos celdas con modelos distintos siguen siendo
# comparables (es justo lo que se quiere comparar).
#
# Llama 3 tiene 8.192 tokens de contexto TOTAL (entrada + salida). La condición
# A tiene una mediana de ~14.000 tokens de entrada: no cabe ni un documento.
# Llama 3.1 sube a 131.072 y admite las cuatro condiciones. Por eso 3.1 es el
# modelo abierto de referencia aquí; 3 se conserva porque su límite de contexto
# es, en sí mismo, un dato sobre el coste de no estructurar la entrada.
MODELOS_POR_ALIAS = {
    "llama-3-8b":    "meta-llama/Meta-Llama-3-8B-Instruct",
    "llama-3.1-8b":  "meta-llama/Llama-3.1-8B-Instruct",
    # Cierre del eje de capacidad por arriba. Misma familia y mismo tokenizador
    # que el 8B, de modo que entre las dos celdas lo único que cambia es el
    # tamaño: eso es lo que hace que el eje sea un eje. En bfloat16 son ~140 GB
    # y no caben en 96, así que hay que cuantizar, y la cuantización forma
    # parte de la identidad del modelo: va en el alias y por tanto en el nombre
    # de la celda.
    #
    # -fp8: se sirve con vLLM, que ejecuta el formato en FP8 de forma nativa.
    #   OJO: este mismo punto de control cargado con `transformers` a secas NO
    #   corre en FP8. `compressed-tensors` instala un gancho que descomprime el
    #   modelo a bfloat16 en la primera pasada hacia delante, con lo que los
    #   65 GiB se convierten en ~140 y la tarjeta se queda sin memoria en los
    #   26 fármacos. Medido, no supuesto.
    # -nf4: cuantización en el momento de la carga con bitsandbytes, desde el
    #   punto de control sin cuantizar. ~40 GiB residentes, no necesita
    #   servidor, y la pérdida de calidad es mayor que en FP8: hay que
    #   declararla en el artículo.
    "llama-3.3-70b-fp8": "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
    "llama-3.3-70b-nf4": "meta-llama/Llama-3.3-70B-Instruct",
    # Alternativas SIN licencia restringida, por si la aprobación de Meta se
    # atasca. Mistral Nemo es Apache 2.0 y tiene 128K de contexto, así que
    # admite las cuatro condiciones igual que Llama 3.1.
    "mistral-nemo-12b": "mistralai/Mistral-Nemo-Instruct-2407",
    "qwen2.5-7b":       "Qwen/Qwen2.5-7B-Instruct",
    # Razonadores. NO son celdas de la matriz principal: su presupuesto de
    # salida se reparte entre el razonamiento y la respuesta, así que no
    # compiten en igualdad con los modelos de instrucción. Se ejecutan como
    # análisis aparte (ver ESFUERZO_RAZONAMIENTO).
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "qwen3-32b":    "Qwen/Qwen3-32B",
}
CONTEXTO_POR_ALIAS = {"llama-3-8b": 8_192, "llama-3.1-8b": 131_072,
                      "llama-3.3-70b-fp8": 131_072, "llama-3.3-70b-nf4": 131_072,
                      "mistral-nemo-12b": 128_000,
                      # Qwen2.5 son 32.768 nativos: cubre la mediana de A
                      # (~14.200) pero no sus dos documentos mayores.
                      "qwen2.5-7b": 32_768,
                      "gpt-oss-120b": 131_072, "qwen3-32b": 32_768}

# Cómo se carga cada modelo. Lo que no aparece aquí se carga en bfloat16.
# "auto" deja que transformers respete la cuantización del punto de control,
# que es lo que hace falta con los pesos FP8 del 70B y con el MXFP4 nativo de
# gpt-oss.
CARGA_POR_ALIAS = {
    "gpt-oss-120b":      {"dtype": "auto"},   # MXFP4 nativo del punto de control
    "llama-3.3-70b-nf4": {"cuantizacion": "nf4"},
}

# Modelos que NO se cargan en el proceso sino que se consultan en un servidor
# local compatible con la API de OpenAI (vLLM). La ventaja no es solo que
# ejecuta FP8 de verdad: vLLM agrupa peticiones y va un orden de magnitud más
# rápido que `transformers` generando de una en una. Y vive en su propio
# entorno virtual, así que no toca la instalación de torch de la máquina.
SERVIDOR_POR_ALIAS = {
    "llama-3.3-70b-fp8": os.getenv("VLLM_URL", "http://localhost:8000/v1"),
    # Nemo se sirve igual que el 70B: un solo servidor cada vez, mismo puerto.
    # No se pueden levantar los dos a la vez sin repartir la memoria, y no hace
    # falta: las celdas se ejecutan en serie.
    "mistral-nemo-12b": os.getenv("VLLM_URL", "http://localhost:8000/v1"),
}


# Documentos en vuelo a la vez contra un modelo servido. Con uno solo, vLLM
# atiende "Running: 1 reqs" y la GPU se pasa la mitad del tiempo esperando: el
# 70B daba 19 tokens/s, igual que transformers. Agrupando peticiones el
# rendimiento agregado se multiplica. No altera ningún resultado: cada
# documento es una llamada independiente con el mismo prompt y temperatura 0.
# Cuatro y no más: la caché de atención del servidor da para unos 80.000
# tokens y un documento de la condición C ocupa hasta 19.400, así que caben
# cuatro. Con seis, vLLM encola y la latencia de cada petición se dispara sin
# que el rendimiento agregado mejore.
PARALELO_SERVIDO = int(os.getenv("PARALELO_SERVIDO", "4"))

# Tiempo máximo por petición HTTP. El cliente de OpenAI corta a los 600 s por
# defecto y eso NO sirve aquí: al agrupar peticiones, la latencia individual
# crece aunque el rendimiento agregado mejore, y los documentos grandes se
# pasaban de los diez minutos. Una hora por petición es holgado y el fallo que
# importa —que el servidor no responda— se nota igual.
TIMEOUT_HTTP_S = int(os.getenv("TIMEOUT_HTTP_S", "3600"))


def es_servido(alias: str) -> bool:
    return alias in SERVIDOR_POR_ALIAS

# Razonadores: marcas que cierran el bloque de pensamiento y hay que recortar
# antes de parsear. Si no se recorta, el JSON queda enterrado en la cadena de
# razonamiento y, lo que es peor, el razonamiento suele contener corchetes, de
# modo que el recorte genérico hasta el primer "[" engancharía basura.
MARCAS_FIN_RAZONAMIENTO = {
    "qwen3-32b":    ["</think>"],
    "gpt-oss-120b": ["<|channel|>final<|message|>", "<|start|>assistant<|message|>"],
}

# Esfuerzo de razonamiento, para los modelos que lo admiten. "low" a propósito:
# el presupuesto de salida es fijo y cada token de pensamiento es un token de
# JSON que no se escribe. Con 243 reacciones que enumerar, el margen no sobra.
ESFUERZO_RAZONAMIENTO = os.getenv("ESFUERZO_RAZONAMIENTO", "low")


def es_razonador(alias: str) -> bool:
    return alias in MARCAS_FIN_RAZONAMIENTO

# Presupuesto de SALIDA por modelo. Por defecto el MISMO para todos
# (MAX_TOKENS_RESPUESTA), y a propósito: si un modelo pudiera escribir el doble
# que otro, la comparación entre celdas mediría también el presupuesto y no
# solo el modelo. Se puede subir para un modelo concreto con la variable de
# entorno MAX_TOKENS_<ALIAS>, pero entonces es un análisis de sensibilidad
# aparte, no una celda de la matriz principal.
#
# Nótese que el límite que ata NO es el contexto: el documento mayor de la
# condición A son ~42.700 tokens de entrada y Llama 3.1 admite 131.072. Lo que
# se agota es la salida.
def max_tokens_de(alias: str) -> int:
    clave = "MAX_TOKENS_" + alias.upper().replace("-", "_").replace(".", "_")
    return int(os.getenv(clave, MAX_TOKENS_RESPUESTA))


MODELO_OPENAI = os.getenv("MODELO_OPENAI", "gpt-4o")
MODELO_LLAMA  = os.getenv("LLAMA_MODEL_ID", "meta-llama/Meta-Llama-3-8B-Instruct")

# ──────────────────────────────────────────────────────────────────────
# PARÁMETROS DE GENERACIÓN — idénticos en todas las celdas
# ──────────────────────────────────────────────────────────────────────
TEMPERATURA          = 0.0
MAX_TOKENS_RESPUESTA = int(os.getenv("MAX_TOKENS_RESP", "16000"))

# Llama local: se fuerza determinismo (el pipeline original usaba
# temperature=0.1 con do_sample=True, es decir estocástico).
LLAMA_DO_SAMPLE = False

# Umbral de conmutación WHOLE/SECTIONAL del pipeline original.
MAX_CHARS_WHOLE = int(os.getenv("MAX_CHARS_WHOLE", "120000"))

# ──────────────────────────────────────────────────────────────────────
# FALLBACK POR TRUNCAMIENTO
# ──────────────────────────────────────────────────────────────────────
# El pipeline original conmuta a SECTIONAL según el tamaño de la ENTRADA
# (MAX_CHARS_WHOLE). Pero la restricción que ata es la SALIDA: con
# MAX_TOKENS_RESPUESTA agotado la respuesta se corta, y eso depende de cuántas
# reacciones haya que escribir, no de lo largo que sea el documento. En el
# corpus de evaluación el árbol más grande (37.092 caracteres) no se trunca
# mientras que uno de 29.601 sí, porque tiene más reacciones.
#
# Con el fallback activo, cuando `finish_reason == "length"` el documento se
# reprocesa partiendo la entrada —recorrido por secciones en C y C', troceado
# por líneas en A y B— dentro de la MISMA ejecución. Una sola orden produce
# siempre una celda completa, sin depender del estado de corridas anteriores.
#
# La variante queda marcada en dos sitios: en el nombre de la celda (sufijo
# `__fb`) y en la huella de configuración, de modo que agregar_matriz.py no
# puede mezclar celdas con fallback y sin él.
#
#   FALLBACK_TRUNCADO=0  reproduce el comportamiento publicado (salidas cortadas)
#   FALLBACK_TRUNCADO=1  celdas completas  (por defecto)
# Por defecto APAGADO, y no por comodidad: medido. Partir la entrada recupera
# recall en los documentos cortados pero cuesta más precisión de la que gana.
# Sobre los tres fármacos truncados, el recall sube y la precisión baja, con F1
# neto igual o peor (ver NOTAS_HALLAZGOS.md §9). Y hay una razón de diseño
# además de la empírica: sin fallback, las cuatro condiciones compiten bajo el
# MISMO presupuesto de salida, así que la comparación A/B/C' /C es limpia. Con
# fallback, cada condición se parte con un mecanismo distinto —troceado por
# caracteres en A y B, recorrido por secciones en C y C'— y entonces la celda
# mide representación MÁS mecanismo de partición. El fallback es un segundo
# experimento, no el ajuste por defecto del primero.
FALLBACK_TRUNCADO = os.getenv("FALLBACK_TRUNCADO", "0") == "1"

# Tamaño de trozo al partir la entrada en las condiciones A y B, que no tienen
# secciones que recorrer.
MAX_CHARS_TROZO = int(os.getenv("MAX_CHARS_TROZO", "30000"))

# Estrategia por celda:
#   "auto"      → WHOLE o SECTIONAL según MAX_CHARS_WHOLE (comportamiento original)
#   "whole"     → fuerza WHOLE siempre
#   "sectional" → fuerza SECTIONAL siempre
# Para la comparación WHOLE vs SECTIONAL se ejecutan las celdas
# C/gpt-4o/whole y C/gpt-4o/sectional sobre los documentos que superan el umbral.
ESTRATEGIA_POR_DEFECTO = "auto"

# ──────────────────────────────────────────────────────────────────────
# MATCHER DE EVALUACIÓN — FIJADO (esto es la parte "antes" de B5)
# ──────────────────────────────────────────────────────────────────────
# Un único backend y un único modelo para toda la matriz.
#   backend "local" → sentence-transformers en GPU, reproducible y sin coste
#   backend "openai" → text-embedding-3-small (era el defecto del código original)
# Se usa el backend de OpenAI (text-embedding-3-small) porque no necesita torch
# y evita la cadena de pines rígidos de macOS x86_64. Para la ablación lo que
# importa es que TODAS las celdas se midan con el mismo matcher, y así es.
# La reejecución con SapBERT y con BioLORD queda para la validación (B5), donde
# lo que hay que demostrar es que el orden entre condiciones no cambia.
MATCHER_BACKEND = os.getenv("MATCHER_BACKEND", "openai")

# El modelo por defecto depende del backend: pedirle "text-embedding-3-small"
# a sentence-transformers es un error silencioso que acaba en una descarga
# fallida de Hugging Face, no en un mensaje útil.
_MODELO_POR_DEFECTO = {
    "openai": "text-embedding-3-small",
    "local":  "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR",
}
MATCHER_MODELO = os.getenv(
    "MATCHER_MODELO", _MODELO_POR_DEFECTO.get(MATCHER_BACKEND, "text-embedding-3-small")
)
MATCHER_UMBRAL = float(os.getenv("MATCHER_UMBRAL", "0.72"))

# Cota inferior: con umbral > 1 ningún par se acepta por embeddings, de modo que
# sólo cuentan las coincidencias exactas tras normalización. Ver son_equivalentes().
MATCHER_UMBRAL_EXACTO = 1.01

# Segundo matcher, para la parte "después" de B5 (robustez del resultado).
# Se elige SapBERT multilingüe porque es el OPUESTO del publicado en los tres
# ejes que importan: dominio biomédico frente a propósito general, entrenado
# con sinónimos de UMLS frente a texto web, y multilingüe de verdad frente a
# centrado en inglés. Que dos modelos generalistas coincidieran no demostraría
# nada. El tercero queda disponible por si se quiere una réplica más.
MATCHER_MODELO_ALT  = "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR"
MATCHER_MODELO_ALT2 = "FremyCompany/BioLORD-2023-M"

# ──────────────────────────────────────────────────────────────────────
# ALIAS DE FRECUENCIA — el cubo colapsado del ground truth
# ──────────────────────────────────────────────────────────────────────
# El ground truth etiqueta 441 anotaciones (22,8 %) como "NO FRECUENTE", que es
# el nombre que recibió el cubo colapsado al preparar el corpus. En
# `7_preparar_ground_truth.ipynb` la intención está escrita:
#
#     "NO FRECUENTE": ["RARA", "MUY RARA", "NO FRECUENTE"]
#
# pero esa normalización quedó comentada en el notebook y nunca se aplicó, y el
# evaluador no tiene entrada para ese literal. Resultado: para esas 441 filas el
# único valor aceptado sería la cadena literal "NO FRECUENTE", que ningún
# extractor emite. Son fallos garantizados por construcción.
#
# El evaluador YA implementa ese mismo colapso, con otro nombre:
#
#     FREQ_MATCH_MAP["Poco frecuente"] = {"Poco frecuente", "Rara", "Muy rara"}
#
# que es exactamente el esquema de cuatro niveles que declara el artículo
# (Very common / Common / Uncommon / Not specified, con Rare y Very rare
# plegadas en Uncommon). Por tanto basta normalizar "NO FRECUENTE" a
# "Poco frecuente" para que el colapso previsto entre en vigor.
#
# Activado por defecto: sin él, el 22,8 % del corpus cuenta como error de
# frecuencia por un literal sin mapear. Para reproducir la corrida publicada:
#     FREQ_ALIAS=0 python evaluar_celda.py --todas
FREQ_ALIAS_ACTIVO = os.getenv("FREQ_ALIAS", "1") == "1"
FREQ_ALIAS = {"NO FRECUENTE": "Poco frecuente"}

# ──────────────────────────────────────────────────────────────────────
# BOOTSTRAP
# ──────────────────────────────────────────────────────────────────────
BOOTSTRAP_N    = 2000
BOOTSTRAP_SEED = 20260929


# ──────────────────────────────────────────────────────────────────────
# CATA DE VOCABULARIO — ¿basta con dar la lista de clases?
# ──────────────────────────────────────────────────────────────────────
# El análisis de errores mostró que, leyendo HTML crudo, el 89,9 % de los
# fallos de atribución del 8B no son clases de MedDRA sino una taxonomía
# inventada («Sistema nervioso», «Sistema digestivo»). Eso abre una
# explicación alternativa a la del andamiaje: si el problema es de
# VOCABULARIO y no de estructura, bastaría con enumerar las clases válidas
# en el prompt. Es la objeción que un revisor hará, y es barata de probar.
#
#   VOCABULARIO_SOC=0  prompt congelado del experimento principal (por defecto)
#   VOCABULARIO_SOC=1  añade la lista cerrada de las 27 clases
#
# Es una celda ADICIONAL declarada, no un ajuste del experimento principal:
# el sufijo __voc la mantiene en ficheros aparte y la huella de configuración
# impide mezclarla con las catorce celdas base.
VOCABULARIO_SOC = os.getenv("VOCABULARIO_SOC", "0") == "1"

# Las 27 clases de órganos y sistemas de MedDRA, nomenclatura española.
SOC_MEDDRA = (
    "Infecciones e infestaciones",
    "Neoplasias benignas, malignas y no especificadas (incl quistes y pólipos)",
    "Trastornos de la sangre y del sistema linfático",
    "Trastornos del sistema inmunológico",
    "Trastornos endocrinos",
    "Trastornos del metabolismo y de la nutrición",
    "Trastornos psiquiátricos",
    "Trastornos del sistema nervioso",
    "Trastornos oculares",
    "Trastornos del oído y del laberinto",
    "Trastornos cardiacos",
    "Trastornos vasculares",
    "Trastornos respiratorios, torácicos y mediastínicos",
    "Trastornos gastrointestinales",
    "Trastornos hepatobiliares",
    "Trastornos de la piel y del tejido subcutáneo",
    "Trastornos musculoesqueléticos y del tejido conjuntivo",
    "Trastornos renales y urinarios",
    "Trastornos del aparato reproductor y de la mama",
    "Embarazo, puerperio y enfermedades perinatales",
    "Trastornos congénitos, familiares y genéticos",
    "Trastornos generales y alteraciones en el lugar de administración",
    "Exploraciones complementarias",
    "Lesiones traumáticas, intoxicaciones y complicaciones de procedimientos "
    "terapéuticos",
    "Procedimientos médicos y quirúrgicos",
    "Circunstancias sociales",
    "Problemas de utilización de productos",
)


def bloque_vocabulario() -> str:
    """Texto que se añade al prompt de sistema cuando la cata está activa."""
    if not VOCABULARIO_SOC:
        return ""
    lista = "\n".join(f"   - {s}" for s in SOC_MEDDRA)
    return (
        "\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "VOCABULARIO CERRADO DEL CAMPO \"sistema\"\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "El campo \"sistema\" debe ser EXACTAMENTE una de estas 27 clases de\n"
        "MedDRA, copiada literalmente. No inventes nombres de sistema ni uses\n"
        "denominaciones anatómicas propias. Si el texto no permite decidir,\n"
        "elige la más adecuada con conocimiento médico y marca\n"
        "\"sistema_fuente\": \"deducido\".\n\n"
        f"{lista}\n"
    )


def sufijo_celda() -> str:
    """Sufijo que hace visible la variante en el nombre del fichero."""
    return ("__fb" if FALLBACK_TRUNCADO else "") + ("__voc" if VOCABULARIO_SOC else "")


def huella_config() -> str:
    """Hash de los parámetros que definen la comparabilidad entre celdas."""
    relevante = "|".join(
        str(x)
        for x in (
            TEMPERATURA,
            MAX_TOKENS_RESPUESTA,
            LLAMA_DO_SAMPLE,
            MAX_CHARS_WHOLE,
            MATCHER_BACKEND,
            MATCHER_MODELO,
            MATCHER_UMBRAL,
            MODELO_OPENAI,
            MODELO_LLAMA,
            FREQ_ALIAS_ACTIVO,
        )
    )
    # El fallback y su tamaño de trozo solo entran en la huella cuando están
    # activos: un parámetro que no tiene efecto no debe cambiar el hash, para
    # que las celdas ya calculadas sin fallback sigan siendo comparables.
    if FALLBACK_TRUNCADO:
        relevante += f"|fb:{MAX_CHARS_TROZO}"
    # Lo mismo con la cata de vocabulario: solo cuenta cuando está activa, y
    # entonces tiene que contar, porque cambia el prompt y por tanto la celda
    # deja de ser comparable con las catorce base.
    if VOCABULARIO_SOC:
        relevante += f"|voc:{len(SOC_MEDDRA)}"
    return hashlib.sha256(relevante.encode()).hexdigest()[:12]


def resumen() -> dict:
    """Diccionario que se embute en cada fichero de salida, para trazabilidad."""
    return {
        "huella_config": huella_config(),
        "temperatura": TEMPERATURA,
        "max_tokens_respuesta": MAX_TOKENS_RESPUESTA,
        "llama_do_sample": LLAMA_DO_SAMPLE,
        "max_chars_whole": MAX_CHARS_WHOLE,
        "matcher_backend": MATCHER_BACKEND,
        "matcher_modelo": MATCHER_MODELO,
        "matcher_umbral": MATCHER_UMBRAL,
        "modelo_openai": MODELO_OPENAI,
        "modelo_llama": MODELO_LLAMA,
        "freq_alias_activo": FREQ_ALIAS_ACTIVO,
        "fallback_truncado": FALLBACK_TRUNCADO,
        "max_chars_trozo": MAX_CHARS_TROZO,
    }


def comprobar_clave_openai(obligatoria: bool = True) -> str:
    """
    Comprobación previa de la clave de OpenAI. Evita descubrir a mitad del
    primer fármaco que la clave está mal: un 401 después de veinte minutos de
    ejecución cuesta más que este par de líneas.

    Nunca imprime la clave: solo su longitud, su prefijo y sus cuatro últimos
    caracteres, que es lo que hace falta para diagnosticar.
    """
    try:
        from dotenv import load_dotenv
        if ENV_FILE.exists():
            load_dotenv(ENV_FILE, override=True)
    except (ImportError, OSError):
        pass

    clave = os.getenv("OPENAI_API_KEY", "") or ""
    resumen_clave = (f"longitud={len(clave)} prefijo={clave[:8]!r} "
                     f"final={clave[-4:]!r}" if clave else "ausente")

    if not clave:
        import shutil
        import sys as _sys
        try:
            import dotenv  # noqa: F401
            tiene_dotenv = True
        except ImportError:
            tiene_dotenv = False
        msg = ("Falta OPENAI_API_KEY.\n"
               f"    fichero .env esperado: {ENV_FILE}\n"
               f"    intérprete en uso:     {_sys.executable}\n"
               f"    python-dotenv:         "
               f"{'instalado' if tiene_dotenv else 'NO INSTALADO'}\n")
        if not tiene_dotenv:
            msg += ("\nSin python-dotenv el .env no se lee, y por eso la clave\n"
                    "'falta' aunque esté escrita. Lo más probable es que el\n"
                    "entorno activo no sea el de la ablación:\n"
                    "    conda activate farmatox-abl")
        else:
            msg += "\nAñade la línea OPENAI_API_KEY=sk-... al fichero."
    elif not clave.startswith(("sk-", "sk-proj-")):
        msg = (f"OPENAI_API_KEY con formato inesperado ({resumen_clave}).\n"
               "Las claves de OpenAI empiezan por 'sk-' o 'sk-proj-'. Si la tuya\n"
               "empieza por 'k-proj-' le falta la 's' inicial: revisa el .env.")
    elif clave.startswith("sk-proj-") and len(clave) < 100:
        msg = (f"OPENAI_API_KEY parece cortada ({resumen_clave}).\n"
               "Una clave de proyecto ronda los 164 caracteres.")
    else:
        return clave

    if obligatoria:
        raise SystemExit("\n" + msg + "\n")
    print("[AVISO] " + msg)
    return clave


def ruta_publica(p: Path | str) -> str:
    """
    Forma de una ruta que se puede grabar en un fichero de salida versionado:
    relativa a la raíz del repositorio si está dentro de él, y si no solo el
    nombre del fichero. Así los ficheros publicados no llevan rutas personales.
    """
    p = Path(p).expanduser()
    try:
        return p.resolve().relative_to(BASE).as_posix()
    except (ValueError, OSError):
        return p.name


def _estado(p: Path) -> str:
    try:
        return "OK" if p.exists() else "NO ENCONTRADO"
    except OSError as e:                              # entorno restringido
        return f"NO COMPROBABLE ({e.__class__.__name__})"


if __name__ == "__main__":
    import json

    print(json.dumps(resumen(), indent=2, ensure_ascii=False))
    print("\nFICHAS_JSON      :", FICHAS_JSON, "->", _estado(FICHAS_JSON))
    print("MEDICAMENTOS_PKL :", MEDICAMENTOS_PKL, "->", _estado(MEDICAMENTOS_PKL))
    print("GROUND_TRUTH_XLSX:", GROUND_TRUTH_XLSX, "->", _estado(GROUND_TRUTH_XLSX))
    print("ENV_FILE         :", ENV_FILE, "->", _estado(ENV_FILE))
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY   : no definida. Solo hace falta para ejecutar GPT-4o y para\n"
              "                   evaluar términos que no estén en la caché de embeddings.")
    else:
        try:
            comprobar_clave_openai()
            k = os.getenv("OPENAI_API_KEY", "")
            print(f"OPENAI_API_KEY   : OK (longitud {len(k)}, prefijo {k[:8]!r})")
        except SystemExit as e:
            print(f"OPENAI_API_KEY   : PROBLEMA{e}")
