"""
farmatox_evaluador.py
=====================
Evalúa el rendimiento del extractor de reacciones adversas comparando:
  - Ground truth: Excel con columnas CODIGO, MEDICAMENTO, PACTIVO, REACADV, FRECUENCIA, SISTEMA
  - Predicciones:  JSON generado por farmatox_extractor.py

Normalización semántica: embeddings + similitud coseno.
Dos backends seleccionables con --backend:
  • openai  (por defecto) — requiere OPENAI_API_KEY, usa text-embedding-3-small
  • local   — sentence-transformers sobre GPU local (NVIDIA), sin coste

Los embeddings se cachean en disco por backend para no repetir cálculos.

Salida:
  - farmatox_evaluacion.json   → resultados detallados por medicamento + métricas globales
  - farmatox_evaluacion.xlsx   → informe legible con una hoja por medicamento + resumen global

Leyenda colores en el detalle Excel:
  🟢 Verde   — reacción GT encontrada y matcheada en predicción
  🔴 Rojo    — reacción GT NO encontrada en predicción (Falso Negativo)
  🟡 Amarillo — predicción que NO existe en el GT (Falso Positivo)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODELOS RECOMENDADOS PARA EMBEDDINGS LOCALES (sentence-transformers + HuggingFace)
Todos corren bien en una NVIDIA con ≥8 GB VRAM; con 92 GB cualquiera vuela.

Uso general / multilingüe (incluye español):
  • paraphrase-multilingual-mpnet-base-v2   768 dims  ~280 MB  ★ recomendado para este proyecto
  • paraphrase-multilingual-MiniLM-L12-v2   384 dims  ~120 MB  más rápido, algo menos preciso
  • intfloat/multilingual-e5-large          1024 dims  ~560 MB  muy buena calidad multilingüe

Especializado en español:
  • hiiamsid/sentence_similarity_spanish_es  768 dims  ~280 MB  fine-tuned en español
  • PlanTL-GOB-ES/roberta-base-bne           768 dims  ~500 MB  RoBERTa española (BSC)

Especializado en biomedicina (inglés):
  • pritamdeka/S-PubMedBert-MS-MARCO         768 dims  ~420 MB  PubMedBERT fine-tuned
  • allenai-specter                          768 dims  ~440 MB  papers científicos
  • cambridgeltl/SapBERT-from-PubMedBERT    768 dims  ~420 MB  ★ ideal para términos MedDRA

Biomedicina multilingüe (el mejor para este caso de uso):
  • Luyu/bio-simcse-roberta-large            1024 dims  ~1.3 GB  SimCSE bio, multilingüe parcial
  • ugaray96/biobert_v1.1_pubmed_squad2      768 dims  ~420 MB  BioBERT fine-tuned

Consejo: para términos médicos en español, combinar
  paraphrase-multilingual-mpnet-base-v2  o  cambridgeltl/SapBERT-from-PubMedBERT
  da los mejores resultados en benchmarks de normalización de entidades clínicas.

Instalar:
  pip install sentence-transformers torch
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
from __future__ import annotations

# ── stdlib ───────────────────────────────────────────────────────────────────
import html
import json
import os
import re
import sys
import logging
import unicodedata
from pathlib import Path
from typing import Any

# ── third-party ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*a, **kw): pass


# ============================================================
# CONFIGURACIÓN
# ============================================================

# .env en la raíz del repositorio (vendor/ → ablacion_B1_B4/ → raíz);
# se puede apuntar a otro con la variable de entorno FARMATOX_ENV.
ENV_FILE          = Path(os.getenv("FARMATOX_ENV", Path(__file__).resolve().parents[2] / ".env"))
SIM_THRESHOLD     = float(os.getenv("SIM_THRESHOLD", "0.72"))
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "openai")

OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
LOCAL_EMBEDDING_MODEL  = os.getenv(
    "LOCAL_EMBEDDING_MODEL",
    "FremyCompany/BioLORD-2023-M",
)
#"FremyCompany/BioLORD-2023-M"*
#sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2*
#cambridgeltl/SapBERT-from-PubMedBERT
#cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR"*
mapeo_meddra_invertido = {
    
    
    "INFECCIONES E INFESTACIONES": "INFECCIONES E INFESTACIONES",
    "LESIONES TRAUMÁTICAS, INTOXICACIONES Y COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS": [
        "LESIONES TRAUMÁTICAS, INTOXICACIONES Y COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS",
        "LESIONES TRAUMÁTICAS, INTOXICACIONES, COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS"
    ],
    "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS (INCL QUISTES Y PÓLIPOS)": [
        "NEOPLASIAS",
        "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS"
    ],
    "TRASTORNOS DE LA SANGRE Y DEL SISTEMA LINFÁTICO": [
        "TRASTORNOS DE LA SANGRE Y ÓRGANOS HEMATOPOYÉTICOS",
        "TRASTORNOS DEL SISTEMA LINFÁTICO"
    ],
    "TRASTORNOS OCULARES": "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    "TRASTORNOS DEL OÍDO Y DEL LABERINTO": "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    "TRASTORNOS DE LA PIEL Y DEL TEJIDO SUBCUTÁNEO": "TRASTORNOS DE PIEL Y TEJIDOS",
    "TRASTORNOS DEL METABOLISMO Y DE LA NUTRICIÓN": "TRASTORNOS DEL METABOLISMO Y LA NUTRICIÓN",
    "TRASTORNOS CARDÍACOS": "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    "TRASTORNOS VASCULARES": "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    "TRASTORNOS GASTROINTESTINALES": "TRASTORNOS DEL SISTEMA DIGESTIVO",
    "TRASTORNOS ENDOCRINOS": "TRASTORNOS DEL SISTEMA ENDOCRINO",
    "TRASTORNOS RENALES Y URINARIOS": "TRASTORNOS DEL SISTEMA EXCRETOR",
    "TRASTORNOS GENERALES Y ALTERACIONES EN EL LUGAR DE ADMINISTRACIÓN": "TRASTORNOS DEL SISTEMA GENERAL",
    "TRASTORNOS HEPATOBILIARES": "TRASTORNOS DEL SISTEMA HEPATOBILIAR",
    "TRASTORNOS DEL SISTEMA INMUNOLÓGICO": "TRASTORNOS DEL SISTEMA INMUNOLÓGICO",
    "TRASTORNOS MUSCULOESQUELÉTICOS Y DEL TEJIDO CONJUNTIVO": "TRASTORNOS DEL SISTEMA MÚSCULO-ESQUELÉTICO",
    "TRASTORNOS DEL SISTEMA NERVIOSO": "TRASTORNOS DEL SISTEMA NERVIOSO",
    "TRASTORNOS DEL APARATO REPRODUCTOR Y DE LA MAMA": "TRASTORNOS DEL SISTEMA REPRODUCTOR",
    "TRASTORNOS RESPIRATORIOS, TORÁCICOS Y MEDIASTÍNICOS": "TRASTORNOS DEL SISTEMA RESPIRATORIO",
    "TRASTORNOS PSIQUIÁTRICOS": "TRASTORNOS PSIQUIÁTRICOS"
}

FREQ_NORM_MAP = {
    "MUY FRECUENTE":          "Muy frecuente",
    "FRECUENTE":              "Frecuente",
    "POCO FRECUENTE":         "Poco frecuente",
    "RARA":                   "Rara",
    "MUY RARA":               "Muy rara",
    "FRECUENCIA NO CONOCIDA": "Frecuencia no conocida",
    "SIN FRECUENCIA":         "No especificada",
    "NO ESPECIFICADA":        "No especificada",
}

FREQ_MATCH_MAP = {
    "Muy frecuente": {
        "Muy frecuente",
    },
    "Frecuente": {
        "Frecuente",
    },
    "Poco frecuente": {
        "Poco frecuente",
        "Rara",
        "Muy rara",
    },

    "Frecuencia no conocida": {
        "Frecuencia no conocida",
        "No especificada",
    },
    "No especificada": {
        "No especificada",
        "Frecuencia no conocida",
        # sin referencia → cualquier valor es aceptable
    },
}
# Colores Excel
_COLOR_HEADER  = "1F4E79"
_COLOR_SUBHDR  = "2E75B6"
_COLOR_OK      = "C6EFCE"   # verde  — TP (match correcto)
_COLOR_FAIL    = "FFCCCC"   # rojo   — FN (GT sin match en predicción)
_COLOR_FP      = "FFE699"   # amarillo — FP (predicción sin match en GT)
_COLOR_NEUTRAL = "DDEBF7"

# Anchuras de columna para el log
_W_REAC = 35
_W_SIST = 30
_W_FREQ = 20
_W_PA   = 22

# Marcador interno para identificar filas FP en el detalle
_FP_MARKER = "__FP__"

SOC_A_CIMA = {

    # ── CARDIOVASCULAR ────────────────────────────────────────────────────────
    # MedDRA lo divide en dos SOC; CIMA los une en uno
    "trastornos cardíacos":                                    "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    "cardiopatías":                                            "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    "trastornos vasculares":                                   "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    "vasculopatías":                                           "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    # Inglés
    "cardiac disorders":                                       "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",
    "vascular disorders":                                      "TRASTORNOS DEL SISTEMA CARDIOVASCULAR",

    # ── SANGRE Y HEMATOPOYÉTICOS ──────────────────────────────────────────────
    "trastornos de la sangre y del sistema linfático":         "TRASTORNOS DE LA SANGRE Y ÓRGANOS HEMATOPOYÉTICOS",
    "enfermedades de la sangre y del sistema linfático":       "TRASTORNOS DE LA SANGRE Y ÓRGANOS HEMATOPOYÉTICOS",
    "trastornos del sistema linfático":                        "TRASTORNOS DE LA SANGRE Y ÓRGANOS HEMATOPOYÉTICOS",
    # Inglés
    "blood and lymphatic system disorders":                    "TRASTORNOS DE LA SANGRE Y ÓRGANOS HEMATOPOYÉTICOS",
    "lymphatic system disorders":                              "TRASTORNOS DE LA SANGRE Y ÓRGANOS HEMATOPOYÉTICOS",

    # ── ÓRGANOS DE LOS SENTIDOS ───────────────────────────────────────────────
    # MedDRA lo divide en dos SOC; CIMA los une en uno
    "trastornos oculares":                                     "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    "trastornos del ojo":                                      "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    "trastornos del oído y del laberinto":                     "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    "trastornos del oído":                                     "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    # Inglés
    "eye disorders":                                           "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",
    "ear and labyrinth disorders":                             "TRASTORNOS DE ÓRGANOS DE LOS SENTIDOS",

    # ── PIEL Y TEJIDOS ────────────────────────────────────────────────────────
    "trastornos de la piel y del tejido subcutáneo":           "TRASTORNOS DE PIEL Y TEJIDOS",
    "trastornos cutáneos":                                     "TRASTORNOS DE PIEL Y TEJIDOS",
    # Inglés
    "skin and subcutaneous tissue disorders":                  "TRASTORNOS DE PIEL Y TEJIDOS",

    # ── METABOLISMO Y NUTRICIÓN ───────────────────────────────────────────────
    "trastornos del metabolismo y de la nutrición":            "TRASTORNOS DEL METABOLISMO Y LA NUTRICIÓN",
    "trastornos metabólicos y nutricionales":                  "TRASTORNOS DEL METABOLISMO Y LA NUTRICIÓN",
    # Inglés
    "metabolism and nutrition disorders":                      "TRASTORNOS DEL METABOLISMO Y LA NUTRICIÓN",

    # ── DIGESTIVO ─────────────────────────────────────────────────────────────
    "trastornos gastrointestinales":                           "TRASTORNOS DEL SISTEMA DIGESTIVO",
    "trastornos del aparato digestivo":                        "TRASTORNOS DEL SISTEMA DIGESTIVO",
    # Inglés
    "gastrointestinal disorders":                              "TRASTORNOS DEL SISTEMA DIGESTIVO",

    # ── ENDOCRINO ─────────────────────────────────────────────────────────────
    "trastornos endocrinos":                                   "TRASTORNOS DEL SISTEMA ENDOCRINO",
    # Inglés
    "endocrine disorders":                                     "TRASTORNOS DEL SISTEMA ENDOCRINO",

    # ── EXCRETOR (renal y urinario) ───────────────────────────────────────────
    "trastornos renales y urinarios":                          "TRASTORNOS DEL SISTEMA EXCRETOR",
    "nefropatías y trastornos urinarios":                      "TRASTORNOS DEL SISTEMA EXCRETOR",
    # Inglés
    "renal and urinary disorders":                             "TRASTORNOS DEL SISTEMA EXCRETOR",

    # ── GENERAL ───────────────────────────────────────────────────────────────
    "trastornos generales y alteraciones en el lugar de administración": "TRASTORNOS DEL SISTEMA GENERAL",
    "trastornos generales":                                    "TRASTORNOS DEL SISTEMA GENERAL",
    "trastornos quirúrgicos y médicos":                        "TRASTORNOS DEL SISTEMA GENERAL",
    "trastornos sociales":                                     "TRASTORNOS DEL SISTEMA GENERAL",
    "productos medicinales incorrectos":                       "TRASTORNOS DEL SISTEMA GENERAL",
    # Inglés
    "general disorders and administration site conditions":    "TRASTORNOS DEL SISTEMA GENERAL",
    "general disorders":                                       "TRASTORNOS DEL SISTEMA GENERAL",

    # ── HEPATOBILIAR ──────────────────────────────────────────────────────────
    "trastornos hepatobiliares":                               "TRASTORNOS DEL SISTEMA HEPATOBILIAR",
    # Inglés
    "hepatobiliary disorders":                                 "TRASTORNOS DEL SISTEMA HEPATOBILIAR",

    # ── INMUNOLÓGICO ──────────────────────────────────────────────────────────
    "trastornos del sistema inmunológico":                     "TRASTORNOS DEL SISTEMA INMUNOLÓGICO",
    "trastornos inmunitarios":                                 "TRASTORNOS DEL SISTEMA INMUNOLÓGICO",
    # Inglés
    "immune system disorders":                                 "TRASTORNOS DEL SISTEMA INMUNOLÓGICO",

    # ── MÚSCULO-ESQUELÉTICO ───────────────────────────────────────────────────
    "trastornos musculoesqueléticos y del tejido conjuntivo":  "TRASTORNOS DEL SISTEMA MÚSCULO-ESQUELÉTICO",
    "trastornos musculoesqueléticos":                          "TRASTORNOS DEL SISTEMA MÚSCULO-ESQUELÉTICO",
    # Inglés
    "musculoskeletal and connective tissue disorders":         "TRASTORNOS DEL SISTEMA MÚSCULO-ESQUELÉTICO",

    # ── NERVIOSO ──────────────────────────────────────────────────────────────
    "trastornos del sistema nervioso":                         "TRASTORNOS DEL SISTEMA NERVIOSO",
    "trastornos neurológicos":                                 "TRASTORNOS DEL SISTEMA NERVIOSO",
    # Inglés
    "nervous system disorders":                                "TRASTORNOS DEL SISTEMA NERVIOSO",

    # ── REPRODUCTOR ───────────────────────────────────────────────────────────
    "trastornos del aparato reproductor y de la mama":         "TRASTORNOS DEL SISTEMA REPRODUCTOR",
    "trastornos reproductivos y mamarios":                     "TRASTORNOS DEL SISTEMA REPRODUCTOR",
    # Inglés
    "reproductive system and breast disorders":                "TRASTORNOS DEL SISTEMA REPRODUCTOR",

    # ── RESPIRATORIO ──────────────────────────────────────────────────────────
    "trastornos respiratorios, torácicos y mediastínicos":     "TRASTORNOS DEL SISTEMA RESPIRATORIO",
    "trastornos respiratorios":                                "TRASTORNOS DEL SISTEMA RESPIRATORIO",
    # Inglés
    "respiratory, thoracic and mediastinal disorders":         "TRASTORNOS DEL SISTEMA RESPIRATORIO",

    # ── PSIQUIÁTRICO ──────────────────────────────────────────────────────────
    "trastornos psiquiátricos":                                "TRASTORNOS PSIQUIÁTRICOS",
    "trastornos mentales":                                     "TRASTORNOS PSIQUIÁTRICOS",
    # Inglés
    "psychiatric disorders":                                   "TRASTORNOS PSIQUIÁTRICOS",

    # ── NEOPLASIAS ────────────────────────────────────────────────────────────
    "neoplasias benignas, malignas y no especificadas (incluidos quistes y pólipos)": "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS",
    "neoplasias benignas, malignas y no especificadas (incl quistes y pólipos)":      "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS",
    "neoplasias benignas, malignas y no especificadas":        "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS",
    "neoplasias":                                              "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS",
    # Inglés
    "neoplasms benign, malignant and unspecified (incl cysts and polyps)": "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS",
    "neoplasms":                                               "NEOPLASIAS BENIGNAS, MALIGNAS Y NO ESPECIFICADAS",

    # ── EXPLORACIONES COMPLEMENTARIAS ─────────────────────────────────────────
    "exploraciones complementarias":                           "EXPLORACIONES COMPLEMENTARIAS",
    "pruebas complementarias":                                 "EXPLORACIONES COMPLEMENTARIAS",
    "pruebas de laboratorio":                                  "EXPLORACIONES COMPLEMENTARIAS",
    "investigaciones":                                         "EXPLORACIONES COMPLEMENTARIAS",
    # Inglés
    "investigations":                                          "EXPLORACIONES COMPLEMENTARIAS",

    # ── EMBARAZO Y PUERPERIO ──────────────────────────────────────────────────
    "embarazo, puerperio y enfermedades perinatales":          "EMBARAZO, PUERPERIO Y ENFERMEDADES PERINATALES",
    # Inglés
    "pregnancy, puerperium and perinatal conditions":          "EMBARAZO, PUERPERIO Y ENFERMEDADES PERINATALES",

    # ── LESIONES TRAUMÁTICAS ──────────────────────────────────────────────────
    "traumatismos, intoxicaciones y complicaciones de procedimientos terapéuticos":      "LESIONES TRAUMÁTICAS, INTOXICACIONES Y COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS",
    "lesiones traumáticas, intoxicaciones y complicaciones de procedimientos terapéuticos": "LESIONES TRAUMÁTICAS, INTOXICACIONES Y COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS",
    "lesiones traumáticas, intoxicaciones, complicaciones de procedimientos terapéuticos":  "LESIONES TRAUMÁTICAS, INTOXICACIONES Y COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS",
    # Inglés
    "injury, poisoning and procedural complications":          "LESIONES TRAUMÁTICAS, INTOXICACIONES Y COMPLICACIONES DE PROCEDIMIENTOS TERAPÉUTICOS",

    # ── INFECCIONES ───────────────────────────────────────────────────────────
    "infecciones e infestaciones":                             "INFECCIONES E INFESTACIONES",
    # Inglés
    "infections and infestations":                             "INFECCIONES E INFESTACIONES",

    # ── PROCEDIMIENTOS ────────────────────────────────────────────────────────
    "procedimientos quirúrgicos y médicos":                    "TRASTORNOS DEL SISTEMA GENERAL",
    # Inglés
    "surgical and medical procedures":                         "TRASTORNOS DEL SISTEMA GENERAL",

    # ── CONDICIONES SOCIALES ──────────────────────────────────────────────────
    "condiciones sociales":                                    "TRASTORNOS DEL SISTEMA GENERAL",
    # Inglés
    "social circumstances":                                    "TRASTORNOS DEL SISTEMA GENERAL",
}

# Conjunto de valores CIMA válidos para lookup rápido
_CIMA_VALORES = {v.upper() for v in SOC_A_CIMA.values()}

# ============================================================
# LOGGING — compatible con Jupyter
# ============================================================

def _setup_logger(
    name: str = "farmatox",
    log_file: str = "farmatox_evaluador.log"
) -> logging.Logger:
    """
    Crea (o reutiliza) un logger con handler a stdout y a fichero.
    Seguro para re-ejecución en Jupyter: limpia handlers previos.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.propagate = False
    return logger


log = _setup_logger()


# ============================================================
# CACHÉ DE EMBEDDINGS
# ============================================================

_emb_cache: dict[str, list[float]] = {}
_cache_modificada: bool = False

# Carpeta de las cachés: la de la ablación (vendor/ → ablacion_B1_B4/), sea cual
# sea el directorio desde el que se lance. Se cambia con FARMATOX_CACHE_DIR.
_DIR_CACHE = Path(os.getenv("FARMATOX_CACHE_DIR", Path(__file__).resolve().parents[1]))
_active_cache_path: Path = _DIR_CACHE / "embeddings_cache_openai.json"

# Marca de "sin clave": se evalúa solo con los embeddings que ya están en caché.
SOLO_CACHE = object()


#def _cache_path(backend: str) -> Path:
#    return Path(f"embeddings_cache_{backend}.json")
def _cache_path(backend: str) -> Path:
    if backend == "local":
        # Incluye el nombre del modelo en el fichero de caché
        model_slug = LOCAL_EMBEDDING_MODEL.replace("/", "_").replace("-", "_")
        return _DIR_CACHE / f"embeddings_cache_local_{model_slug}.json"
    return _DIR_CACHE / f"embeddings_cache_{backend}.json"

def _cargar_cache(backend: str) -> None:
    """
    Carga la caché de embeddings. Si no existe el .json pero sí su versión
    comprimida (.json.gz, la que se distribuye con el repositorio), se lee
    esa. Al guardar se escribe siempre el .json sin comprimir.
    """
    global _emb_cache, _active_cache_path, _cache_modificada
    import gzip
    _active_cache_path = _cache_path(backend)
    _cache_modificada = False
    comprimida = _active_cache_path.with_name(_active_cache_path.name + ".gz")
    if _active_cache_path.exists():
        with open(_active_cache_path, "r", encoding="utf-8") as f:
            _emb_cache = json.load(f)
        log.info("Caché [%s] cargada: %d entradas.", backend, len(_emb_cache))
    elif comprimida.exists():
        with gzip.open(comprimida, "rt", encoding="utf-8") as f:
            _emb_cache = json.load(f)
        log.info("Caché [%s] cargada de %s: %d entradas.",
                 backend, comprimida.name, len(_emb_cache))
    else:
        _emb_cache = {}


def _guardar_cache() -> None:
    # Si no se ha calculado ningún embedding nuevo, no hay nada que guardar
    # (y no se reescribe un fichero de decenas de MB en cada fármaco).
    if not _cache_modificada:
        return
    # Escritura atomica: si el proceso muere a mitad, el fichero vivo
    # sigue intacto porque solo se sustituye al final y de una pieza.
    import os, tempfile
    destino = Path(_active_cache_path)
    fd, tmp = tempfile.mkstemp(dir=str(destino.parent), suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_emb_cache, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        with open(tmp, "r", encoding="utf-8") as f:
            json.load(f)          # no publicar un JSON roto
        os.replace(tmp, destino)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ============================================================
# MODELO LOCAL (sentence-transformers)
# ============================================================

_local_st_model = None


def _init_local_model(model_name: str) -> None:
    global _local_st_model
    if _local_st_model is not None:
        return
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers no está instalado.\n"
            "Ejecuta:  pip install sentence-transformers"
        )
    log.info("Cargando modelo local '%s' en GPU...", model_name)
    _local_st_model = SentenceTransformer(model_name, device="cuda")
    log.info("Modelo local listo.")


# ============================================================
# EMBEDDINGS
# ============================================================

def _get_embedding(texto: str, client: Any) -> list[float]:
    global _cache_modificada
    key = texto.strip().lower()
    if key in _emb_cache:
        return _emb_cache[key]
    if client is SOLO_CACHE:
        raise RuntimeError(
            f"El término {key!r} no está en la caché de embeddings y no hay "
            "OPENAI_API_KEY para calcularlo. Añade la clave al fichero .env de "
            "la raíz del repositorio."
        )
    _cache_modificada = True
    if client is not None:
        resp = client.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=[key])
        vec = resp.data[0].embedding
    else:
        vec = _local_st_model.encode(key, normalize_embeddings=True).tolist()
    _emb_cache[key] = vec
    return vec


def similitud_coseno(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def son_equivalentes(
    t1: str, t2: str, client: Any, umbral: float = SIM_THRESHOLD
) -> tuple[bool, float]:
    """Compara dos términos mediante embeddings. Devuelve (es_equivalente, score)."""
    n1, n2 = _normalizar_texto(t1), _normalizar_texto(t2)
    if n1 == n2:
        return True, 1.0
    e1 = _get_embedding(n1, client)
    e2 = _get_embedding(n2, client)
    score = round(similitud_coseno(e1, e2), 2)
    return score >= umbral, score


def inicializar_embeddings(
    backend: str, local_model: str = LOCAL_EMBEDDING_MODEL
) -> Any:
    _cargar_cache(backend)
    if backend == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            # Sin clave se puede evaluar igual si todos los términos están en la
            # caché (la que acompaña al repositorio cubre las salidas publicadas).
            log.info("Sin OPENAI_API_KEY: se usan solo los %d embeddings de la caché.",
                     len(_emb_cache))
            return SOLO_CACHE
        from openai import OpenAI
        log.info("Backend embeddings: OpenAI (%s)", OPENAI_EMBEDDING_MODEL)
        return OpenAI(api_key=api_key)
    elif backend == "local":
        _init_local_model(local_model)
        log.info("Backend embeddings: local (%s) en CUDA", local_model)
        return None
    else:
        raise ValueError(f"Backend desconocido: '{backend}'. Elige 'openai' o 'local'.")


# ============================================================
# NORMALIZACIÓN DE TEXTO Y FRECUENCIA
# ============================================================

def _normalizar_texto(t: str) -> str:
    if not t:
        return ""
    t = html.unescape(t)   # entidades de la condicion A: &#243; -> o
    t = t.strip().lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _normalizar_frecuencia(f: str) -> str:
    if not f:
        return "No especificada"
    return FREQ_NORM_MAP.get(f.strip().upper(), f.strip())


# ============================================================
# CARGA DE DATOS
# ============================================================

def cargar_ground_truth(ruta_excel: str | Path) -> pd.DataFrame:
    """
    Lee el Excel de ground truth.
    dtype=str protege los ceros iniciales en la columna CODIGO.
    Se elimina el sufijo '.0' que pandas puede añadir si la celda era numérica.
    NO se aplica zfill: el código se usa tal cual viene del Excel.
    """
    df = pd.read_excel(ruta_excel, dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={
        "CODIGO":      "codigo",
        "MEDICAMENTO": "medicamento",
        "PACTIVO":     "pactivo",
        "REACADV":     "reaccion",
        "FRECUENCIA":  "frecuencia",
        "SISTEMA":     "sistema",
    })
    df = df.fillna("")
    df["codigo"] = (
        df["codigo"]
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)   # elimina ".0" residual de float→str
    )
    df["frecuencia"] = df["frecuencia"].apply(_normalizar_frecuencia)
    log.info(
        "Ground truth: %d filas, %d medicamentos únicos.",
        len(df), df["codigo"].nunique()
    )
    return df


def cargar_predicciones(ruta_json: str | Path) -> dict[str, list[dict]]:
    """
    Lee el JSON de predicciones generado por farmatox_extractor.py.
    El id_medicamento se usa tal cual (str), sin transformaciones.
    """
    with open(ruta_json, "r", encoding="utf-8") as f:
        datos = json.load(f)
    pred: dict[str, list[dict]] = {}
    for registro in datos:
        mid = str(registro["id_medicamento"]).strip()
        pred[mid] = registro.get("reacciones", [])
    log.info("Predicciones: %d medicamentos.", len(pred))
    return pred


# ============================================================
# CHEQUEO DE COBERTURA
# ============================================================

def _chequeo_cobertura(
    codigos_gt: list[str],
    pred_map:   dict[str, list[dict]],
    gt_df:      pd.DataFrame,
) -> bool:
    """
    Cruza los códigos del GT con las predicciones disponibles.
    - Si todos están presentes: continúa automáticamente.
    - Si faltan algunos: muestra cuáles y pregunta si continuar.
    Devuelve True para continuar, False para cancelar.
    """
    encontrados:    list[tuple[str, str]] = []
    no_encontrados: list[tuple[str, str]] = []

    for codigo in codigos_gt:
        nombre = gt_df[gt_df["codigo"] == codigo]["medicamento"].iloc[0]
        if codigo in pred_map:
            encontrados.append((codigo, nombre))
        else:
            no_encontrados.append((codigo, nombre))

    print("\n" + "═" * 72)
    print("  COBERTURA DE EVALUACIÓN")
    print("═" * 72)
    print(f"\n  ✅  Medicamentos encontrados en predicciones: {len(encontrados)}")
    for cod, nom in encontrados:
        print(f"       {cod}  —  {nom}")

    if no_encontrados:
        print(f"\n  ❌  Medicamentos SIN predicciones (se saltarán): {len(no_encontrados)}")
        for cod, nom in no_encontrados:
            print(f"       {cod}  —  {nom}")
        print("═" * 72)
        print(f"\n  Se evaluarán {len(encontrados)} de {len(codigos_gt)} medicamentos.\n")
        respuesta = input("  ¿Continuar con los medicamentos encontrados? [s/n]: ").strip().lower()
        if respuesta not in ("s", "si", "sí", "y", "yes"):
            print("  Evaluación cancelada.")
            return False
    else:
        print(f"\n  ✅  Cobertura completa — todos los medicamentos tienen predicciones.")
        print("═" * 72)
        print(f"\n  Se evaluarán {len(encontrados)} medicamentos. Iniciando...\n")

    return True


# ============================================================
# MATCHING DE REACCIONES
# ============================================================
# Construir una vez al cargar el módulo
_SOC_NORM = {
    _normalizar_texto(k): v 
    for k, v in SOC_A_CIMA.items()
}
_CIMA_NORM = {
    _normalizar_texto(v): v 
    for v in set(SOC_A_CIMA.values())
}


def _normalizar_sistema(s: str) -> str:
    if not s:
        return ""
    s_norm = _normalizar_texto(s)
    
    # ¿Ya es un término CIMA válido?
    if s_norm in _CIMA_NORM:
        return _CIMA_NORM[s_norm]
    
    # ¿Es un SOC MedDRA con mapeo conocido?
    if s_norm in _SOC_NORM:
        return _SOC_NORM[s_norm]
    
    # Sin match → para el embedding
    return s.strip().upper()

def frecuencias_compatibles(gt_freq: str, pred_freq: str) -> bool:
    gt_norm   = _normalizar_frecuencia(gt_freq)
    pred_norm = _normalizar_frecuencia(pred_freq)
    valores_aceptables = FREQ_MATCH_MAP.get(gt_norm, {gt_norm})
    return pred_norm in valores_aceptables

def _mejor_match(
    gt_row:        pd.Series,
    predichas:     list[dict],
    client:        Any,
    ya_matcheadas: set[int],
) -> tuple[bool, bool, bool, bool, int | None, dict]:
    """
    Busca en `predichas` la primera reacción que encaja semánticamente con gt_row.

    El sistema se normaliza SOC→CIMA antes de comparar, ya que el GT usa
    la clasificación CIMA (agregadora) y las predicciones pueden usar SOC oficial.

    Retorna:
        match_reaccion  : bool
        match_sistema   : bool
        match_frecuencia: bool
        match_pa        : bool
        idx_pred        : índice en predichas del match (o None si no hay)
        scores          : dict con scores de cada campo
    """
    gt_reac = gt_row["reaccion"]
    gt_sist = _normalizar_sistema(gt_row["sistema"])
    gt_freq = _normalizar_frecuencia(gt_row["frecuencia"])
    gt_pa   = gt_row["pactivo"]

    for idx, pred in enumerate(predichas):
        if idx in ya_matcheadas:
            continue

        pred_reac = pred.get("reaccion", "")
        match_reac, score_reac = son_equivalentes(gt_reac, pred_reac, client)

        if not match_reac:
            continue

        # Reacción matcheada → evaluar los demás campos
        pred_sist = _normalizar_sistema(pred.get("sistema", ""))
        pred_freq = _normalizar_frecuencia(pred.get("frecuencia", ""))
        pred_pa   = pred.get("principio_activo", "")
        
        if gt_sist and pred_sist and gt_sist == pred_sist:
            m_sist, score_sist = True, 1.0
        else:
            m_sist, score_sist = son_equivalentes(gt_sist, pred_sist, client)

        #m_sist, score_sist = son_equivalentes(gt_sist, pred_sist, client)
        #m_freq = (_normalizar_frecuencia(gt_freq) == _normalizar_frecuencia(pred_freq))
        m_freq = frecuencias_compatibles(gt_freq, pred_freq)
        m_pa,   score_pa   = son_equivalentes(gt_pa, pred_pa, client)

        scores = {
            "reaccion":   score_reac,
            "sistema":    score_sist,
            "frecuencia": 1.0 if m_freq else 0.0,
            "pactivo":    score_pa,
        }
        return True, m_sist, m_freq, m_pa, idx, scores

    return False, False, False, False, None, {}


# ============================================================
# MÉTRICAS
# ============================================================

def _calcular_metricas(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "Precision": round(precision, 4),
        "Recall":    round(recall, 4),
        "F1":        round(f1, 4),
    }

def _metrica_condicional(tp_campo: int, n_matcheadas: int) -> dict:
    """
    Métrica condicional: dado que la reacción matcheó,
    ¿cuán bien se extrae este campo?
    Denominador = número de reacciones matcheadas.
    No penaliza por FP/FN de reacción.
    """
    if n_matcheadas == 0:
        return {
            "precision_condicional": 0.0,
            "n_matcheadas": 0,
            "tp_campo": 0,
        }
    return {
        "precision_condicional": round(tp_campo / n_matcheadas, 4),
        "n_matcheadas":          n_matcheadas,
        "tp_campo":              tp_campo,
    }
# ============================================================
# LOG TABULADO POR MEDICAMENTO
# ============================================================

def _ok(b: bool) -> str:
    return "✓" if b else "✗"


def _log_cabecera_medicamento(
    codigo: str, nombre: str, n_gt: int, n_pred: int
) -> None:
    sep = "═" * 160
    log.info(sep)
    log.info(
        "  MEDICAMENTO: %s (%s)   |   GT: %d reacciones   |   Predichas: %d",
        nombre, codigo, n_gt, n_pred
    )
    log.info(sep)
    log.info(
        "  %-*s %-*s %5s %3s  |  %-*s %-*s %5s %3s  |  %-*s %-*s %5s %3s  |  %-*s %-*s %5s %3s",
        _W_REAC, "GT REACCIÓN",   _W_REAC, "PRED REACCIÓN",   "SCORE", "OK",
        _W_SIST, "GT SISTEMA",    _W_SIST, "PRED SISTEMA",    "SCORE", "OK",
        _W_FREQ, "GT FRECUENCIA", _W_FREQ, "PRED FRECUENCIA", "SCORE", "OK",
        _W_PA,   "GT P.ACTIVO",   _W_PA,   "PRED P.ACTIVO",   "SCORE", "OK",
    )
    log.info("-" * 160)


def _log_fila(
    gt_reac: str,  pred_reac: str,  score_reac: float,  ok_reac: bool,
    gt_sist: str,  pred_sist: str,  score_sist: float,  ok_sist: bool,
    gt_freq: str,  pred_freq: str,  score_freq: float,  ok_freq: bool,
    gt_pa:   str,  pred_pa:   str,  score_pa:   float,  ok_pa:   bool,
) -> None:
    log.info(
        "  %-*s %-*s %5.2f %3s  |  %-*s %-*s %5.2f %3s  |  %-*s %-*s %5.2f %3s  |  %-*s %-*s %5.2f %3s",
        _W_REAC, gt_reac[:_W_REAC],  _W_REAC, pred_reac[:_W_REAC],  score_reac, _ok(ok_reac),
        _W_SIST, gt_sist[:_W_SIST],  _W_SIST, pred_sist[:_W_SIST],  score_sist, _ok(ok_sist),
        _W_FREQ, gt_freq[:_W_FREQ],  _W_FREQ, pred_freq[:_W_FREQ],  score_freq, _ok(ok_freq),
        _W_PA,   gt_pa[:_W_PA],      _W_PA,   pred_pa[:_W_PA],      score_pa,   _ok(ok_pa),
    )


# ============================================================
# EVALUACIÓN POR MEDICAMENTO
# ============================================================

def evaluar_medicamento(
    codigo:    str,
    nombre:    str,
    gt_rows:   pd.DataFrame,
    predichas: list[dict],
    client:    Any,
) -> dict:
    n_gt   = len(gt_rows)
    n_pred = len(predichas)

    # ── Contadores campo individual (sobre todo el corpus) ───────────────────
    tp_reac = fn_reac = 0

    # ── Contadores campo individual (solo sobre TP de reacción) ─────────────
    tp_sist_ind = 0
    tp_freq_ind = 0
    tp_pa_ind   = 0
    n_reac_matcheadas = 0

    # ── Contadores tripletas combinadas ──────────────────────────────────────
    tp_RS = tp_RF = tp_RSF = tp_RSFPA = 0

    ya_matcheadas: set[int] = set()
    filas_detalle: list[dict] = []

    _log_cabecera_medicamento(codigo, nombre, n_gt, n_pred)

    # ── Paso 1: iterar sobre el GT (detecta TP y FN) ────────────────────────
    for _, gt_row in gt_rows.iterrows():
        m_reac, m_sist, m_freq, m_pa, idx, scores = _mejor_match(
            gt_row, predichas, client, ya_matcheadas
        )

        pred_match    = predichas[idx] if m_reac else {}
        pred_reac_str = pred_match.get("reaccion", "—")                          if m_reac else "NO ENCONTRADA"
        pred_sist_str = pred_match.get("sistema", "—")                           if m_reac else "—"
        pred_freq_str = _normalizar_frecuencia(pred_match.get("frecuencia", "")) if m_reac else "—"
        pred_pa_str   = pred_match.get("principio_activo", "—")                  if m_reac else "—"

        _log_fila(
            gt_row["reaccion"],                           pred_reac_str, scores.get("reaccion",   0.0), m_reac,
            gt_row["sistema"],                            pred_sist_str, scores.get("sistema",    0.0), m_sist,
            _normalizar_frecuencia(gt_row["frecuencia"]), pred_freq_str, scores.get("frecuencia", 0.0), m_freq,
            gt_row["pactivo"],                            pred_pa_str,   scores.get("pactivo",    0.0), m_pa,
        )

        if m_reac:
            tp_reac += 1
            ya_matcheadas.add(idx)
            n_reac_matcheadas += 1

            # Nivel 1 individual — solo sobre TP de reacción
            tp_sist_ind += int(m_sist)
            tp_freq_ind += int(m_freq)
            tp_pa_ind   += int(m_pa)

            # Nivel 2 tripletas
            tp_RS    += int(m_sist)
            tp_RF    += int(m_freq)
            tp_RSF   += int(m_sist and m_freq)
            tp_RSFPA += int(m_sist and m_freq and m_pa)
        else:
            fn_reac += 1

        filas_detalle.append({
            "tipo":             "TP" if m_reac else "FN",
            "gt_reaccion":      gt_row["reaccion"],
            "gt_sistema":       gt_row["sistema"],
            "gt_frecuencia":    gt_row["frecuencia"],
            "gt_pactivo":       gt_row["pactivo"],
            "pred_reaccion":    pred_reac_str,
            "pred_sistema":     pred_sist_str,
            "pred_frecuencia":  pred_freq_str,
            "pred_pactivo":     pred_pa_str,
            "score_reaccion":   scores.get("reaccion",   0.0),
            "score_sistema":    scores.get("sistema",    0.0),
            "score_frecuencia": scores.get("frecuencia", 0.0),
            "score_pactivo":    scores.get("pactivo",    0.0),
            "match_reaccion":   m_reac,
            "match_sistema":    m_sist,
            "match_frecuencia": m_freq,
            "match_pactivo":    m_pa,
        })

    # ── Paso 2: predicciones no matcheadas → Falsos Positivos ───────────────
    fp_reac = n_pred - len(ya_matcheadas)

    for idx, pred in enumerate(predichas):
        if idx in ya_matcheadas:
            continue
        pred_reac_str = pred.get("reaccion", "")
        pred_sist_str = pred.get("sistema", "")
        pred_freq_str = _normalizar_frecuencia(pred.get("frecuencia", ""))
        pred_pa_str   = pred.get("principio_activo", "")

        log.info(
            "  [FP] PRED sin match en GT: reaccion='%s'  sistema='%s'",
            pred_reac_str, pred_sist_str
        )

        filas_detalle.append({
            "tipo":             "FP",
            "gt_reaccion":      _FP_MARKER,
            "gt_sistema":       "",
            "gt_frecuencia":    "",
            "gt_pactivo":       "",
            "pred_reaccion":    pred_reac_str,
            "pred_sistema":     pred_sist_str,
            "pred_frecuencia":  pred_freq_str,
            "pred_pactivo":     pred_pa_str,
            "score_reaccion":   0.0,
            "score_sistema":    0.0,
            "score_frecuencia": 0.0,
            "score_pactivo":    0.0,
            "match_reaccion":   False,
            "match_sistema":    False,
            "match_frecuencia": False,
            "match_pactivo":    False,
        })

    # ── Nivel 1: métricas campo individual sobre todo el corpus ─────────────
    metricas_reaccion = _calcular_metricas(tp_reac, fp_reac, fn_reac)

    def _metrica_individual(tp_campo):
        fp = (n_reac_matcheadas - tp_campo) + fp_reac
        fn = (n_reac_matcheadas - tp_campo) + fn_reac
        return _calcular_metricas(tp_campo, fp, fn)

    metricas_sistema_ind    = _metrica_individual(tp_sist_ind)
    metricas_frecuencia_ind = _metrica_individual(tp_freq_ind)
    metricas_pa_ind         = _metrica_individual(tp_pa_ind)

    # ── Nivel 2: métricas tripletas combinadas ───────────────────────────────
    def _metricas_combo(tp_combo: int) -> dict:
        fp = (tp_reac - tp_combo) + fp_reac
        fn = fn_reac + (tp_reac - tp_combo)
        return _calcular_metricas(tp_combo, fp, fn)

    # ── Nivel 3: métricas condicionales dado reacción correcta ──────────────
    metricas_sist_cond = _metrica_condicional(tp_sist_ind, n_reac_matcheadas)
    metricas_freq_cond = _metrica_condicional(tp_freq_ind, n_reac_matcheadas)
    metricas_pa_cond   = _metrica_condicional(tp_pa_ind,   n_reac_matcheadas)

    # ── Log resumen ──────────────────────────────────────────────────────────
    log.info("")
    log.info("  RESUMEN MÉTRICAS — %s", nombre)
    log.info("  %-42s %6s %6s %6s", "Campo", "Prec", "Rec", "F1")
    log.info("  " + "-" * 62)
    for campo, met in [
        ("reaccion",              metricas_reaccion),
        ("sistema_individual",    metricas_sistema_ind),
        ("frecuencia_individual", metricas_frecuencia_ind),
        ("pa_individual",         metricas_pa_ind),
    ]:
        log.info(
            "  %-42s %6.2f %6.2f %6.2f",
            campo, met["Precision"], met["Recall"], met["F1"]
        )
    log.info("  " + "-" * 62)
    log.info("  CONDICIONALES (dado reacción correcta) — n_matcheadas=%d", n_reac_matcheadas)
    for campo, met in [
        ("sistema_dado_reaccion",    metricas_sist_cond),
        ("frecuencia_dado_reaccion", metricas_freq_cond),
        ("pa_dado_reaccion",         metricas_pa_cond),
    ]:
        log.info(
            "  %-42s %6.2f",
            campo, met["precision_condicional"]
        )
    log.info("")

    return {
        "codigo":      codigo,
        "medicamento": nombre,
        "n_gt":        n_gt,
        "n_pred":      n_pred,
        "metricas": {
            # Nivel 1 — campo individual sobre todo el corpus
            "reaccion":              metricas_reaccion,
            "sistema_individual":    metricas_sistema_ind,
            "frecuencia_individual": metricas_frecuencia_ind,
            "pa_individual":         metricas_pa_ind,

            # Nivel 2 — tripletas combinadas
            "reaccion+sistema":               _metricas_combo(tp_RS),
            "reaccion+frecuencia":            _metricas_combo(tp_RF),
            "reaccion+sistema+frecuencia":    _metricas_combo(tp_RSF),
            "reaccion+sistema+frecuencia+pa": _metricas_combo(tp_RSFPA),

            # Nivel 3 — condicionales dado reacción correcta
            "sistema_dado_reaccion":    metricas_sist_cond,
            "frecuencia_dado_reaccion": metricas_freq_cond,
            "pa_dado_reaccion":         metricas_pa_cond,
        },
        "detalle": filas_detalle,
    }


# ============================================================
# MÉTRICAS GLOBALES (micro-average sobre todos los medicamentos)
# ============================================================

def metricas_globales(resultados: list[dict]) -> dict:
    # Campos con estructura estándar TP/FP/FN
    campos_standard = [
        "reaccion",
        "sistema_individual",
        "frecuencia_individual",
        "pa_individual",
        "reaccion+sistema",
        "reaccion+frecuencia",
        "reaccion+sistema+frecuencia",
        "reaccion+sistema+frecuencia+pa",
    ]
    # Campos con estructura condicional
    campos_condicionales = [
        "sistema_dado_reaccion",
        "frecuencia_dado_reaccion",
        "pa_dado_reaccion",
    ]

    globales: dict[str, dict] = {}

    # ── Micro y macro average para campos standard ───────────────────────────
    for campo in campos_standard:
        # Micro
        tp = sum(r["metricas"][campo]["TP"] for r in resultados)
        fp = sum(r["metricas"][campo]["FP"] for r in resultados)
        fn = sum(r["metricas"][campo]["FN"] for r in resultados)
        micro = _calcular_metricas(tp, fp, fn)

        # Macro
        precs = [r["metricas"][campo]["Precision"] for r in resultados]
        recs  = [r["metricas"][campo]["Recall"]    for r in resultados]
        f1s   = [r["metricas"][campo]["F1"]        for r in resultados]

        globales[campo] = {
            "micro_TP":        micro["TP"],
            "micro_FP":        micro["FP"],
            "micro_FN":        micro["FN"],
            "micro_Precision": micro["Precision"],
            "micro_Recall":    micro["Recall"],
            "micro_F1":        micro["F1"],
            "macro_Precision": round(sum(precs) / len(precs), 4),
            "macro_Recall":    round(sum(recs)  / len(recs),  4),
            "macro_F1":        round(sum(f1s)   / len(f1s),   4),
        }

    # ── Condicionales — agrega sobre total de reacciones matcheadas ──────────
    for campo in campos_condicionales:
        tp_total  = sum(r["metricas"][campo]["tp_campo"]    for r in resultados)
        n_total   = sum(r["metricas"][campo]["n_matcheadas"] for r in resultados)
        prec_list = [r["metricas"][campo]["precision_condicional"] for r in resultados]

        globales[campo] = {
            "micro_precision_condicional": round(tp_total / n_total, 4) if n_total > 0 else 0.0,
            "macro_precision_condicional": round(sum(prec_list) / len(prec_list), 4),
            "tp_total":    tp_total,
            "n_matcheadas": n_total,
        }

    return globales

# ============================================================
# EXPORTACIÓN EXCEL — estilos
# ============================================================

def _header_style(cell, bg: str = _COLOR_HEADER) -> None:
    cell.font      = Font(bold=True, color="FFFFFF", size=11)
    cell.fill      = PatternFill("solid", start_color=bg)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


# ============================================================
# EXPORTACIÓN EXCEL — hoja RESUMEN
# ============================================================

"""def _escribir_resumen(ws, resultados: list[dict], globales: dict) -> None:
    campos_orden = [
        "reaccion",
        "sistema",
        "frecuencia",
        "principio_activo",
        "reaccion+sistema",
        "reaccion+frecuencia",
        "reaccion+sistema+frecuencia",
        "reaccion+sistema+frecuencia+pa",
    ]
    metricas_cols = ["TP", "FP", "FN", "Precision", "Recall", "F1"]

    # Título
    ws.merge_cells("A1:N1")
    ws["A1"] = "EVALUACIÓN GLOBAL — FARMATOX EXTRACTOR"
    ws["A1"].font      = Font(bold=True, size=14, color="FFFFFF")
    ws["A1"].fill      = PatternFill("solid", start_color=_COLOR_HEADER)
    ws["A1"].alignment = Alignment(horizontal="center")

    # Leyenda colores
    row = 2
    ws.cell(row, 1, "Leyenda:").font = Font(bold=True)
    ws.cell(row, 2, "🟢 TP: match correcto")
    ws.cell(row, 3, "🔴 FN: GT sin match en predicción")
    ws.cell(row, 4, "🟡 FP: predicción sin match en GT")
    row += 1

    # Cabecera métricas globales
    ws.cell(row, 1, "Campo evaluado").font = Font(bold=True)
    for ci, m in enumerate(metricas_cols, 2):
        _header_style(ws.cell(row, ci, m), _COLOR_SUBHDR)
    row += 1

    # Filas métricas globales
    for campo in campos_orden:
        met = globales[campo]
        ws.cell(row, 1, campo)
        ws.cell(row, 2, met["TP"])
        ws.cell(row, 3, met["FP"])
        ws.cell(row, 4, met["FN"])
        ws.cell(row, 5, _pct(met["Precision"]))
        ws.cell(row, 6, _pct(met["Recall"]))
        ws.cell(row, 7, _pct(met["F1"]))
        color = (
            _COLOR_OK      if met["F1"] >= 0.75 else
            _COLOR_NEUTRAL if met["F1"] >= 0.50 else
            _COLOR_FAIL
        )
        for col in range(1, 8):
            ws.cell(row, col).fill = PatternFill("solid", start_color=color)
        row += 1

    row += 1

    # Cabecera tabla por medicamento
    ws.cell(row, 1, "Resultados por medicamento").font = Font(bold=True, size=12)
    row += 1

    hdrs = [
        "Código", "Medicamento", "N GT", "N Pred",
        "Prec Reacción", "Rec Reacción", "F1 Reacción",
        "F1 Sistema",    "F1 Frecuencia", "F1 P.Activo",
        "F1 R+S",        "F1 R+F",        "F1 R+S+F",    "F1 R+S+F+PA",
    ]
    for ci, h in enumerate(hdrs, 1):
        _header_style(ws.cell(row, ci, h), _COLOR_SUBHDR)
    row += 1

    for res in resultados:
        m = res["metricas"]
        ws.cell(row,  1, res["codigo"])
        ws.cell(row,  2, res["medicamento"])
        ws.cell(row,  3, res["n_gt"])
        ws.cell(row,  4, res["n_pred"])
        ws.cell(row,  5, _pct(m["reaccion"]["Precision"]))
        ws.cell(row,  6, _pct(m["reaccion"]["Recall"]))
        ws.cell(row,  7, _pct(m["reaccion"]["F1"]))
        ws.cell(row,  8, _pct(m["sistema"]["F1"]))
        ws.cell(row,  9, _pct(m["frecuencia"]["F1"]))
        ws.cell(row, 10, _pct(m["principio_activo"]["F1"]))
        ws.cell(row, 11, _pct(m["reaccion+sistema"]["F1"]))
        ws.cell(row, 12, _pct(m["reaccion+frecuencia"]["F1"]))
        ws.cell(row, 13, _pct(m["reaccion+sistema+frecuencia"]["F1"]))
        ws.cell(row, 14, _pct(m["reaccion+sistema+frecuencia+pa"]["F1"]))
        row += 1

    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 35
    for col in range(3, 15):
        ws.column_dimensions[get_column_letter(col)].width = 16

"""
def _escribir_resumen(ws, resultados: list[dict], globales: dict) -> None:

    campos_standard = [
        "reaccion",
        "sistema_individual",
        "frecuencia_individual",
        "pa_individual",
        "reaccion+sistema",
        "reaccion+frecuencia",
        "reaccion+sistema+frecuencia",
        "reaccion+sistema+frecuencia+pa",
    ]
    campos_cond = [
        "sistema_dado_reaccion",
        "frecuencia_dado_reaccion",
        "pa_dado_reaccion",
    ]

    # Título principal
    ws.merge_cells("A1:R1")
    ws["A1"] = "EVALUACIÓN GLOBAL — FARMATOX EXTRACTOR"
    ws["A1"].font      = Font(bold=True, size=14, color="FFFFFF")
    ws["A1"].fill      = PatternFill("solid", start_color=_COLOR_HEADER)
    ws["A1"].alignment = Alignment(horizontal="center")

    row = 2
    ws.cell(row, 1, "Leyenda:").font = Font(bold=True)
    ws.cell(row, 2, "🟢 TP: match correcto")
    ws.cell(row, 3, "🔴 FN: GT sin match")
    ws.cell(row, 4, "🟡 FP: predicción sin match en GT")
    row += 2

    # ── BLOQUE NIVEL 1+2: MICRO-AVERAGE ──────────────────────────────────────
    ws.merge_cells(f"A{row}:G{row}")
    ws[f"A{row}"] = "MICRO-AVERAGE — conteos agregados sobre todo el corpus (métrica principal)"
    ws[f"A{row}"].font = Font(bold=True, size=11, color="FFFFFF")
    ws[f"A{row}"].fill = PatternFill("solid", start_color=_COLOR_HEADER)
    row += 1

    for ci, h in enumerate(["Campo", "TP", "FP", "FN", "Precision", "Recall", "F1"], 1):
        _header_style(ws.cell(row, ci, h), _COLOR_SUBHDR)
    row += 1

    for campo in campos_standard:
        met = globales[campo]
        ws.cell(row, 1, campo)
        ws.cell(row, 2, met["micro_TP"])
        ws.cell(row, 3, met["micro_FP"])
        ws.cell(row, 4, met["micro_FN"])
        ws.cell(row, 5, _pct(met["micro_Precision"]))
        ws.cell(row, 6, _pct(met["micro_Recall"]))
        ws.cell(row, 7, _pct(met["micro_F1"]))
        color = (
            _COLOR_OK      if met["micro_F1"] >= 0.75 else
            _COLOR_NEUTRAL if met["micro_F1"] >= 0.50 else
            _COLOR_FAIL
        )
        for col in range(1, 8):
            ws.cell(row, col).fill = PatternFill("solid", start_color=color)
        row += 1

    row += 1

    # ── BLOQUE NIVEL 1+2: MACRO-AVERAGE ──────────────────────────────────────
    ws.merge_cells(f"A{row}:D{row}")
    ws[f"A{row}"] = "MACRO-AVERAGE — media por medicamento (igual peso a cada drug)"
    ws[f"A{row}"].font = Font(bold=True, size=11, color="FFFFFF")
    ws[f"A{row}"].fill = PatternFill("solid", start_color="4A4A8A")
    row += 1

    for ci, h in enumerate(["Campo", "Precision", "Recall", "F1"], 1):
        _header_style(ws.cell(row, ci, h), "6B6BAA")
    row += 1

    for campo in campos_standard:
        met = globales[campo]
        ws.cell(row, 1, campo)
        ws.cell(row, 2, _pct(met["macro_Precision"]))
        ws.cell(row, 3, _pct(met["macro_Recall"]))
        ws.cell(row, 4, _pct(met["macro_F1"]))
        color = (
            _COLOR_OK      if met["macro_F1"] >= 0.75 else
            _COLOR_NEUTRAL if met["macro_F1"] >= 0.50 else
            _COLOR_FAIL
        )
        for col in range(1, 5):
            ws.cell(row, col).fill = PatternFill("solid", start_color=color)
        row += 1

    row += 1

    # ── BLOQUE NIVEL 3: CONDICIONALES ────────────────────────────────────────
    ws.merge_cells(f"A{row}:D{row}")
    ws[f"A{row}"] = "MÉTRICAS CONDICIONALES — precisión dado que la reacción fue correctamente identificada"
    ws[f"A{row}"].font = Font(bold=True, size=11, color="FFFFFF")
    ws[f"A{row}"].fill = PatternFill("solid", start_color="2E7D32")
    row += 1

    for ci, h in enumerate(["Campo", "Micro Prec. Cond.", "Macro Prec. Cond.", "N matcheadas"], 1):
        _header_style(ws.cell(row, ci, h), "388E3C")
    row += 1

    for campo in campos_cond:
        met = globales[campo]
        ws.cell(row, 1, campo)
        ws.cell(row, 2, _pct(met["micro_precision_condicional"]))
        ws.cell(row, 3, _pct(met["macro_precision_condicional"]))
        ws.cell(row, 4, met["n_matcheadas"])
        color = (
            _COLOR_OK      if met["micro_precision_condicional"] >= 0.75 else
            _COLOR_NEUTRAL if met["micro_precision_condicional"] >= 0.50 else
            _COLOR_FAIL
        )
        for col in range(1, 5):
            ws.cell(row, col).fill = PatternFill("solid", start_color=color)
        row += 1

    row += 1

    # ── TABLA POR MEDICAMENTO ─────────────────────────────────────────────────
    ws.merge_cells(f"A{row}:N{row}")
    ws[f"A{row}"] = "RESULTADOS POR MEDICAMENTO"
    ws[f"A{row}"].font = Font(bold=True, size=11, color="FFFFFF")
    ws[f"A{row}"].fill = PatternFill("solid", start_color=_COLOR_HEADER)
    row += 1

    hdrs = [
        "Código", "Medicamento", "N GT", "N Pred",
        "F1 Reacción",
        "F1 Sistema Ind.", "F1 Freq. Ind.", "F1 PA Ind.",
        "F1 R+S", "F1 R+F", "F1 R+S+F", "F1 R+S+F+PA",
        "Prec Sist. Cond.", "Prec Freq. Cond.", "Prec PA Cond.",
    ]
    for ci, h in enumerate(hdrs, 1):
        _header_style(ws.cell(row, ci, h), _COLOR_SUBHDR)
    row += 1

    for res in resultados:
        m = res["metricas"]
        ws.cell(row,  1, res["codigo"])
        ws.cell(row,  2, res["medicamento"])
        ws.cell(row,  3, res["n_gt"])
        ws.cell(row,  4, res["n_pred"])
        ws.cell(row,  5, _pct(m["reaccion"]["F1"]))
        ws.cell(row,  6, _pct(m["sistema_individual"]["F1"]))
        ws.cell(row,  7, _pct(m["frecuencia_individual"]["F1"]))
        ws.cell(row,  8, _pct(m["pa_individual"]["F1"]))
        ws.cell(row,  9, _pct(m["reaccion+sistema"]["F1"]))
        ws.cell(row, 10, _pct(m["reaccion+frecuencia"]["F1"]))
        ws.cell(row, 11, _pct(m["reaccion+sistema+frecuencia"]["F1"]))
        ws.cell(row, 12, _pct(m["reaccion+sistema+frecuencia+pa"]["F1"]))
        ws.cell(row, 13, _pct(m["sistema_dado_reaccion"]["precision_condicional"]))
        ws.cell(row, 14, _pct(m["frecuencia_dado_reaccion"]["precision_condicional"]))
        ws.cell(row, 15, _pct(m["pa_dado_reaccion"]["precision_condicional"]))

        f1_reac = m["reaccion"]["F1"]
        color = (
            _COLOR_OK      if f1_reac >= 0.75 else
            _COLOR_NEUTRAL if f1_reac >= 0.50 else
            _COLOR_FAIL
        )
        for col in range(1, 16):
            ws.cell(row, col).fill = PatternFill("solid", start_color=color)
        row += 1

    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 35
    for col in range(3, 16):
        ws.column_dimensions[get_column_letter(col)].width = 16      
# ============================================================
# EXPORTACIÓN EXCEL — hoja por medicamento
# ============================================================

def _escribir_medicamento(ws, res: dict) -> None:
    nombre = res["medicamento"]
    codigo = res["codigo"]

    ws.merge_cells("A1:P1")
    ws["A1"] = (
        f"{nombre} (ID: {codigo})  —  "
        f"GT: {res['n_gt']} reacciones  |  Predichas: {res['n_pred']}"
    )
    ws["A1"].font      = Font(bold=True, size=12, color="FFFFFF")
    ws["A1"].fill      = PatternFill("solid", start_color=_COLOR_HEADER)
    ws["A1"].alignment = Alignment(horizontal="left")

    row = 2
    ws.cell(row, 1, "🟢 TP: match correcto").font    = Font(color="375623")
    ws.cell(row, 3, "🔴 FN: GT sin match").font       = Font(color="9C0006")
    ws.cell(row, 5, "🟡 FP: predicción sin match").font = Font(color="7D6608")
    row += 1

    # ── NIVEL 1+2: métricas estándar ─────────────────────────────────────────
    ws.cell(row, 1, "MÉTRICAS NIVEL 1+2").font = Font(bold=True, size=11)
    row += 1

    for ci, h in enumerate(["Campo", "TP", "FP", "FN", "Precision", "Recall", "F1"], 1):
        _header_style(ws.cell(row, ci, h), _COLOR_SUBHDR)
    row += 1

    campos_standard = [
        "reaccion",
        "sistema_individual",
        "frecuencia_individual",
        "pa_individual",
        "reaccion+sistema",
        "reaccion+frecuencia",
        "reaccion+sistema+frecuencia",
        "reaccion+sistema+frecuencia+pa",
    ]
    for campo in campos_standard:
        met = res["metricas"][campo]
        ws.cell(row, 1, campo)
        ws.cell(row, 2, met["TP"])
        ws.cell(row, 3, met["FP"])
        ws.cell(row, 4, met["FN"])
        ws.cell(row, 5, _pct(met["Precision"]))
        ws.cell(row, 6, _pct(met["Recall"]))
        ws.cell(row, 7, _pct(met["F1"]))
        color = (
            _COLOR_OK      if met["F1"] >= 0.75 else
            _COLOR_NEUTRAL if met["F1"] >= 0.50 else
            _COLOR_FAIL
        )
        for ci in range(1, 8):
            ws.cell(row, ci).fill = PatternFill("solid", start_color=color)
        row += 1

    row += 1

    # ── NIVEL 3: métricas condicionales ──────────────────────────────────────
    ws.cell(row, 1, "MÉTRICAS CONDICIONALES (dado reacción correcta)").font = Font(bold=True, size=11)
    row += 1

    for ci, h in enumerate(["Campo", "Prec. Condicional", "N matcheadas", "TP campo"], 1):
        _header_style(ws.cell(row, ci, h), "388E3C")
    row += 1

    campos_cond = [
        "sistema_dado_reaccion",
        "frecuencia_dado_reaccion",
        "pa_dado_reaccion",
    ]
    for campo in campos_cond:
        met = res["metricas"][campo]
        ws.cell(row, 1, campo)
        ws.cell(row, 2, _pct(met["precision_condicional"]))
        ws.cell(row, 3, met["n_matcheadas"])
        ws.cell(row, 4, met["tp_campo"])
        color = (
            _COLOR_OK      if met["precision_condicional"] >= 0.75 else
            _COLOR_NEUTRAL if met["precision_condicional"] >= 0.50 else
            _COLOR_FAIL
        )
        for ci in range(1, 5):
            ws.cell(row, ci).fill = PatternFill("solid", start_color=color)
        row += 1

    row += 1

    # ── DETALLE reacción a reacción ───────────────────────────────────────────
    ws.cell(row, 1, "DETALLE REACCIÓN A REACCIÓN").font = Font(bold=True, size=11)
    ws.cell(row, 10, "🟢 = TP   🔴 = FN   🟡 = FP").font = Font(italic=True)
    row += 1

    det_hdrs = [
        "Tipo", "GT Reacción", "PRED Reacción", "Score", "OK",
        "GT Sistema",    "PRED Sistema",    "Score", "OK",
        "GT Frecuencia", "PRED Frecuencia", "Score", "OK",
        "GT P.Activo",   "PRED P.Activo",   "Score", "OK",
    ]
    for ci, h in enumerate(det_hdrs, 1):
        _header_style(ws.cell(row, ci, h), _COLOR_SUBHDR)
    row += 1

    for fila in res["detalle"]:
        tipo  = fila["tipo"]
        es_fp = (tipo == "FP")
        gt_reac_display = "— (FP: no está en GT)" if es_fp else fila["gt_reaccion"]

        vals = [
            tipo,
            gt_reac_display,       fila["pred_reaccion"],   round(fila["score_reaccion"],   2), "✓" if fila["match_reaccion"]   else "✗",
            fila["gt_sistema"],    fila["pred_sistema"],    round(fila["score_sistema"],    2), "✓" if fila["match_sistema"]    else "✗",
            fila["gt_frecuencia"], fila["pred_frecuencia"], round(fila["score_frecuencia"], 2), "✓" if fila["match_frecuencia"] else "✗",
            fila["gt_pactivo"],    fila["pred_pactivo"],    round(fila["score_pactivo"],    2), "✓" if fila["match_pactivo"]    else "✗",
        ]
        for ci, v in enumerate(vals, 1):
            ws.cell(row, ci, v)

        bg = (
            _COLOR_FP   if es_fp else
            _COLOR_OK   if fila["match_reaccion"] else
            _COLOR_FAIL
        )
        for ci in range(1, 17):
            ws.cell(row, ci).fill = PatternFill("solid", start_color=bg)
        row += 1

    col_widths = [5, 28, 28, 7, 4, 28, 28, 7, 4, 18, 18, 7, 4, 20, 20, 7]
    for ci, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w

# ============================================================
# EXPORTACIÓN EXCEL — entrada principal
# ============================================================

def exportar_excel(
    resultados:  list[dict],
    globales:    dict,
    ruta_salida: str | Path,
) -> None:
    wb = Workbook()
    wb.remove(wb.active)

    _escribir_resumen(wb.create_sheet("RESUMEN"), resultados, globales)

    for res in resultados:
        nombre_hoja = re.sub(r"[\\/:*?\[\]]", "_", res["medicamento"])[:28]
        _escribir_medicamento(wb.create_sheet(nombre_hoja), res)

    wb.save(ruta_salida)
    log.info("Excel guardado en: %s", ruta_salida)


# ============================================================
# RESUMEN EN CONSOLA
# ============================================================

"""def _imprimir_resumen_consola(globales: dict) -> None:
    print("\n" + "═" * 68)
    print(f"  {'CAMPO':<40} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("═" * 68)
    for campo, met in globales.items():
        print(
            f"  {campo:<40} {_pct(met['Precision']):>7} "
            f"{_pct(met['Recall']):>7} {_pct(met['F1']):>7}"
        )
    print("═" * 68 + "\n")
"""    
def _imprimir_resumen_consola(globales: dict) -> None:
    campos_standard = [
        "reaccion", "sistema_individual", "frecuencia_individual", "pa_individual",
        "reaccion+sistema", "reaccion+frecuencia",
        "reaccion+sistema+frecuencia", "reaccion+sistema+frecuencia+pa",
    ]
    campos_cond = [
        "sistema_dado_reaccion",
        "frecuencia_dado_reaccion",
        "pa_dado_reaccion",
    ]

    print("\n" + "═" * 80)
    print("  NIVEL 1+2 — MICRO-AVERAGE")
    print(f"  {'CAMPO':<40} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("─" * 80)
    for campo in campos_standard:
        met = globales[campo]
        print(f"  {campo:<40} {_pct(met['micro_Precision']):>7} "
              f"{_pct(met['micro_Recall']):>7} {_pct(met['micro_F1']):>7}")

    print("\n" + "─" * 80)
    print("  NIVEL 1+2 — MACRO-AVERAGE")
    print(f"  {'CAMPO':<40} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("─" * 80)
    for campo in campos_standard:
        met = globales[campo]
        print(f"  {campo:<40} {_pct(met['macro_Precision']):>7} "
              f"{_pct(met['macro_Recall']):>7} {_pct(met['macro_F1']):>7}")

    print("\n" + "─" * 80)
    print("  NIVEL 3 — CONDICIONALES (dado reacción correcta)")
    print(f"  {'CAMPO':<40} {'Micro':>7} {'Macro':>7} {'N match':>8}")
    print("─" * 80)
    for campo in campos_cond:
        met = globales[campo]
        print(f"  {campo:<40} "
              f"{_pct(met['micro_precision_condicional']):>7} "
              f"{_pct(met['macro_precision_condicional']):>7} "
              f"{met['n_matcheadas']:>8}")
    print("═" * 80 + "\n")


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def evaluar(
    ruta_excel:       str | Path,
    ruta_json_pred:   str | Path,
    ruta_salida_json: str | Path = "farmatox_evaluacion.json",
    ruta_salida_xlsx: str | Path = "farmatox_evaluacion.xlsx",
    backend:          str = EMBEDDING_BACKEND,
    local_model:      str = LOCAL_EMBEDDING_MODEL,
) -> None:
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=True)

    client = inicializar_embeddings(backend, local_model)

    gt_df    = cargar_ground_truth(ruta_excel)
    pred_map = cargar_predicciones(ruta_json_pred)
    
    # ── DEBUG: diagnóstico de códigos ────────────────────────────────────────
    codigos_gt   = set(gt_df["codigo"].unique())
    codigos_pred = set(pred_map.keys())
    solo_en_gt   = codigos_gt - codigos_pred
    solo_en_pred = codigos_pred - codigos_gt
    en_ambos     = codigos_gt & codigos_pred

    print(f"\n  Códigos en GT:          {len(codigos_gt)}")
    print(f"  Códigos en predicciones:{len(codigos_pred)}")
    print(f"  Coinciden:              {len(en_ambos)}")
    if solo_en_gt:
        print(f"\n  ⚠️  En GT pero NO en predicciones: {solo_en_gt}")
        # Mostrar representación exacta para ver espacios o caracteres ocultos
        for c in solo_en_gt:
            print(f"     repr: {repr(c)}")
    if solo_en_pred:
        print(f"\n  ⚠️  En predicciones pero NO en GT: {solo_en_pred}")
        for c in solo_en_pred:
            print(f"     repr: {repr(c)}")
     # ────────────────────────────────────────       
    codigos_gt = gt_df["codigo"].unique().tolist()
    log.info(
        "Medicamentos en GT: %d  |  en predicciones: %d",
        len(codigos_gt), len(pred_map)
    )
    # ── Chequeo de cobertura y confirmación ─────────────────────────────────
    if not _chequeo_cobertura(codigos_gt, pred_map, gt_df):
        return

    # Solo evalúa los medicamentos que tienen predicciones
    codigos_a_evaluar = [c for c in codigos_gt if c in pred_map]
    # ────────────────────────────────────────────────────────────────────────

    resultados: list[dict] = []

    for codigo in codigos_a_evaluar:
        filas_gt  = gt_df[gt_df["codigo"] == codigo].reset_index(drop=True)
        nombre    = filas_gt["medicamento"].iloc[0]
        predichas = pred_map.get(codigo, [])

        log.info(
            "Evaluando %s — %s  (GT: %d, Pred: %d)",
            codigo, nombre, len(filas_gt), len(predichas)
        )

        res = evaluar_medicamento(codigo, nombre, filas_gt, predichas, client)
        resultados.append(res)
        _guardar_cache()

    if not resultados:
        log.warning("No hay resultados que evaluar.")
        return

    globales = metricas_globales(resultados)
    campos_standard = [
    "reaccion", "sistema_individual", "frecuencia_individual", "pa_individual",
    "reaccion+sistema", "reaccion+frecuencia",
    "reaccion+sistema+frecuencia", "reaccion+sistema+frecuencia+pa",
    ]
    campos_cond = [
    "sistema_dado_reaccion",
    "frecuencia_dado_reaccion",
    "pa_dado_reaccion",
    ]

    output = {
    "metricas_globales": {
        "micro": {
            campo: {
                "TP":        globales[campo]["micro_TP"],
                "FP":        globales[campo]["micro_FP"],
                "FN":        globales[campo]["micro_FN"],
                "Precision": globales[campo]["micro_Precision"],
                "Recall":    globales[campo]["micro_Recall"],
                "F1":        globales[campo]["micro_F1"],
            }
            for campo in campos_standard
        },
        "macro": {
            campo: {
                "Precision": globales[campo]["macro_Precision"],
                "Recall":    globales[campo]["macro_Recall"],
                "F1":        globales[campo]["macro_F1"],
            }
            for campo in campos_standard
        },
        "condicional": {
            campo: {
                "micro_precision_condicional": globales[campo]["micro_precision_condicional"],
                "macro_precision_condicional": globales[campo]["macro_precision_condicional"],
                "n_matcheadas":               globales[campo]["n_matcheadas"],
                "tp_total":                   globales[campo]["tp_total"],
            }
            for campo in campos_cond
        },
    },
    "por_medicamento": [
        {
            "codigo":      r["codigo"],
            "medicamento": r["medicamento"],
            "n_gt":        r["n_gt"],
            "n_pred":      r["n_pred"],
            "metricas":    r["metricas"],
        }
        for r in resultados
    ],
}
 
    with open(ruta_salida_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    log.info("JSON guardado en: %s", ruta_salida_json)

    exportar_excel(resultados, globales, ruta_salida_xlsx)
    _guardar_cache()
    _imprimir_resumen_consola(globales)